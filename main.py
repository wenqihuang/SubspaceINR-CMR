import argparse
import os 
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import medutils.visualization as mvs
import medutils
import h5py
from typing import OrderedDict
import seaborn as sns
from data import DynamicMRIDataset
from utils import fft1c_torch, ifft1c_torch, ifft1c_np, read_yaml_to_dict, ndarray2video
from ls import ls_reconstruction
from siren import SirenModel, SirenModel2
import wandb
import torch.nn.functional as F
from mrirecon.algorithms.xdgrasp import XDGRASP
from mrirecon.utils.tv_ops import tv
from scipy.interpolate import make_interp_spline
import hydra
from omegaconf import DictConfig, OmegaConf
from model import SubspaceINRReconstructor
import scipy.io as scio
import matplotlib
matplotlib.use('Agg')


def main(args):
    config = read_yaml_to_dict(args.config_file)
    subject_name = args.subject_name

    file_folder = config['file_folder']
    ncomp = config['ncomp']
    downsampling = config['lr_recon_config']['downsampling']
    nspokes_skip = config['nspokes_skip_start']
    nspokes = config['nspokes_keep']
    coil_select = config['coil_select']
    lr_recon_config = config['lr_recon_config']
    nufft_config = config['nufft_config']
    nufft_config_lr = nufft_config.copy()
    nufft_config_lr['img_dim'] = nufft_config['img_dim'] // downsampling
    nFE = nufft_config['img_dim'] * nufft_config['osf']
    osf = nufft_config['osf']

    # initialize wandb
    exp_id = f"KCL_{subject_name}_down{lr_recon_config['method']}_{downsampling}_ncomp{ncomp}_{args.exp_name}"
    wandb.init(project='SubspaceINR', name=exp_id, config=config, entity=config['wandb_entity'])

    # load the data
    print(f'Loading data from {subject_name}')
    data_file_name = os.path.join(file_folder, subject_name, 'CINE_testrun.h5')
    with h5py.File(data_file_name, 'r', libver='latest', swmr=True) as f:
        kdata = f['fullkdata_real'][coil_select, nspokes_skip:nspokes_skip+nspokes] + \
                1j * f['fullkdata_imag'][coil_select, nspokes_skip:nspokes_skip+nspokes]    # (nc, nspokes, nFE)
        ktraj = f['fullkpos'][:, nspokes_skip:nspokes_skip+nspokes]    # (2, nspokes, nFE), range [-0.5, 0.5]
        csm = f['csm_real'][coil_select] + 1j * f['csm_imag'][coil_select]    # (nc, nFE, nFE)

    # prepare the data for dataset
    print('Preparing the data for dataset')
    kdata = kdata.transpose(1, 0, 2)    # (nspokes, nc, nFE)
    ktraj = ktraj.transpose(1, 2, 0)    # (nspokes, nFE, 2)
    csm = csm.transpose(0, 2, 1)    # (nc, nFE, nFE)
    # normalization
    ktraj *= 2*np.pi    # scale the k-space trajectory to [-pi, pi]
    csm_rss = medutils.mri.rss(csm, coil_axis=0)
    csm = np.nan_to_num(csm/csm_rss)
    kdata_sinogram = ifft1c_np(kdata, dim=-1)    # (nspokes, nc, nFE)
    kdata /= np.abs(kdata_sinogram).max()

    dataset = DynamicMRIDataset(kdata, ktraj, csm, config)    
    kdata_binned, kpos_binned, csm, t_binned = dataset.get_binned_data(bin_size=20, overlap=0.2, downampling=downsampling)

    if os.path.exists(f'./recon_lr_{lr_recon_config["downsampling"]}.npy'):
        print('Loading existing recon_lr.npy')
        M = np.load(f'./recon_lr_{lr_recon_config["downsampling"]}.npy')
        nt = M.shape[0]
        M = torch.from_numpy(M).cuda()
    else:
        print('Reconstructing the image using L+S')
        nt = kdata_binned.shape[0]
        # M = ls_reconstruction(kdata_binned, kpos_binned, csm, nufft_config_lr, lr_recon_config)

        # xdgrasp reconstruction
        xdgrasp_params = {
                # 'kspace': self.kdata,                   # batch, t1, t2, coil, z, y, x
                # 'trajectory': self.traj,                # batch, t1, t2, z, y, x, 2
                # 'smaps': self.csm,                      # coil, z, y, x
                'TVWeight_dim1': 0.03,                  # TV regularization weight for dim1
                'TVWeight_dim2': 0.00,                  # TV regularization weight for dim2
            }
        reconstructor = XDGRASP(xdgrasp_params)
        kdata_binned_xdgrasp = kdata_binned.unsqueeze(-3).unsqueeze(-5)[None].detach().cpu().numpy()     # (t1, nc, nspokes, nFE) -> (1, t1, 1, nc, 1, nspokes, nFE)
        kpos_binned_xdgrasp = kpos_binned.permute(0, 2, 3, 1).unsqueeze(0).unsqueeze(2).unsqueeze(3).detach().cpu().numpy()       # (t1, 2, nspokes, nFE) -> (1, nt, 1, 1, nspokes, nFE, 2)
        csm_xdgrasp = csm[:,None].detach().cpu().numpy()          # (nc, nFE, nFE) -> (nc, 1, nFE, nFE)
        M = reconstructor.run(kdata_binned_xdgrasp, kpos_binned_xdgrasp, csm_xdgrasp, im_size=csm.shape[-2:-1], nround=3, max_iter=30, print_detail=True, plot_detail=False)
        M = M[0,:,0,0,:,:]
        np.save(f'./recon_lr_{lr_recon_config["downsampling"]}.npy', M.detach().cpu().numpy())

    # visualize the low resolution image
    # mvs.imsave(mvs.plot_array(M.abs().detach().cpu().numpy()), f'./exp_log/L+S_down{downsampling}.png')
    # save the image as a video in wandb
    wandb.log({'lr_recon': ndarray2video(M, range=(0, 0.75), fps=10, format='gif')})


    ##### extract discrete temporal basis #####
    print('Extracting discrete temporal basis')
    casorati = M.reshape(nt, -1).T    # (nFE*nFE, nt)
    U, S, VH = torch.linalg.svd(casorati, full_matrices=False)

    # Visualize VH
    plt.figure(figsize=(10, 8))
    sns.heatmap(VH.detach().abs().cpu().numpy(), annot=False, cmap="viridis", cbar=True)
    plt.title("Visualization of Matrix V (Right Singular Vectors) for Simulated Dynamic MRI Data")
    plt.xlabel("Components")
    plt.ylabel("Vectors")
    plt.savefig(f'./exp_log/VH_down{downsampling}.png')
    plt.close()
    wandb.log({'VH': [wandb.Image(f'./exp_log/VH_down{downsampling}.png', caption='Right Singular Vectors')]})


    # keep the first ncomp components
    spatial_coef = U[:, :ncomp].reshape(csm.shape[1], csm.shape[1], ncomp) * S[None, None][:,:,:ncomp]   # (nFE, nFE, ncomp)
    temporal_basis = VH[:ncomp]   # (ncomp, nt)
    # interpolate to higher temporal resolution
    # scale_factor = 100
    # temporal_basis = torch.view_as_real(temporal_basis.resolve_conj()).permute(2,0,1)
    # temporal_basis = F.interpolate(temporal_basis, 
    #                     scale_factor=scale_factor, 
    #                     mode='linear', 
    #                     align_corners=True)
    # temporal_basis = torch.view_as_complex(temporal_basis.permute(1,2,0).contiguous())

    ##### Learn the continuous temporal basis with small SIREN network #####
    # use a small mlp to learn the temporal basis fuctions - from t to temporal basis values

    # Convert PyTorch tensor to numpy array for interpolation
    temporal_basis_np = temporal_basis.detach().cpu().numpy()

    # New nt dimension size
    nt_new = 1000
    t_min = t_binned[0].item()
    t_max = t_binned[-1].item()
    t_new = np.linspace(0, 1, nt_new+1)[:-1] * (t_max - t_min) + t_min

    # Initialize the interpolated basis
    interpolated_basis = np.zeros((ncomp, nt_new), dtype=np.complex64)

    # Interpolate each component
    for i in range(ncomp):
        real_part = np.real(temporal_basis_np[i])
        imag_part = np.imag(temporal_basis_np[i])
        
        spline_real = make_interp_spline(t_binned.detach().cpu().numpy(), real_part, k=3)
        spline_imag = make_interp_spline(t_binned.detach().cpu().numpy(), imag_part, k=3)
        
        interpolated_real = spline_real(t_new)
        interpolated_imag = spline_imag(t_new)
        
        interpolated_basis[i] = interpolated_real + 1j * interpolated_imag

    # Convert back to PyTorch tensor
    temporal_basis = torch.tensor(interpolated_basis, dtype=torch.complex64).cuda()

    temporal_basis = temporal_basis.T
    # temporal_basis = torch.tensor(temporal_basis, dtype=torch.complex64).cuda()
    # temporal_model = SirenModel2(1, 128, 2, ncomp*2, outermost_linear=True, B_sigma=2*np.pi).cuda()
    temporal_model = SirenModel('hashgrid', 1, 256, 2, ncomp*2, outermost_linear=True, B_sigma=2*np.pi).cuda()
    # temporal_model = SirenModel('lipmlp', 1, 256, 2, ncomp*2, outermost_linear=True, B_sigma=2*np.pi).cuda()
    optimizer = torch.optim.Adam(temporal_model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()
    # train the model
    niter = 1000
    loss = torch.inf
    t_new = torch.tensor(t_new, dtype=torch.float32).cuda()
    for i in range(niter):
        optimizer.zero_grad()
        t = t_new.clone().detach().cuda()
        # t = t_binned.clone().detach().cuda()
        # t = torch.linspace(-1, 1, nt).cuda()
        # t = torch.linspace(-1+(20*1.2/2), 1-(20*1.2/2), nt).cuda()
        # t = torch.linspace(-1+(20*1.2/2), 1-(20*1.2/2), nt).cuda()
        output = temporal_model(t[:, None])
        output = output.reshape(t.shape[0], ncomp, 2)
        loss = criterion(output, torch.view_as_real(temporal_basis)) #+ 1e-2*tv(output, 0).abs().mean()
        loss.backward()
        optimizer.step()
        if i % 10 == 0:
            print(f'iter {i}, loss: {loss.item()}')
        if loss < 1e-8:
            break
    output = torch.view_as_complex(output)
    error = (temporal_basis - output)

    # sample more densely in the temporal domain
    nt_hr = 1000
    t_hr = torch.linspace(-1, 1, nt_hr+1)[:-1].cuda()
    output_hr = temporal_model(t_hr[:, None])
    output_hr = output_hr.reshape(nt_hr, ncomp, 2)
    output_hr = torch.view_as_complex(output_hr)

    # Create subplots
    fig, axes = plt.subplots(4, 1)

    # Compute the min and max values across all data for consistent color range
    min_val = min(temporal_basis.abs().min().item(), output.abs().min().item(), error.abs().min().item())
    max_val = max(temporal_basis.abs().max().item(), output.abs().max().item(), error.abs().max().item())

    # Visualize the original temporal basis
    sns.heatmap(temporal_basis.detach().abs().cpu().numpy().T, annot=False, cmap="viridis", cbar=True, ax=axes[0], vmin=min_val, vmax=max_val)
    axes[0].set_title("Original Temporal Basis")
    axes[0].set_ylabel("Components")
    axes[0].set_xlabel("Temporal dimension")
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    # Visualize the learned temporal basis with heatmap
    sns.heatmap(output.detach().abs().cpu().numpy().T, annot=False, cmap="viridis", cbar=True, ax=axes[1], vmin=min_val, vmax=max_val)
    axes[1].set_title("Learned Temporal Basis")
    axes[1].set_ylabel("Components")
    axes[1].set_xlabel("Temporal dimension")
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    # Visualize the error between the original and learned temporal basis
    sns.heatmap(np.abs(error.detach().abs().cpu().numpy()).T, annot=False, cmap="viridis", cbar=True, ax=axes[2], vmin=0, vmax=max(np.abs(min_val), max_val))
    axes[2].set_title("Error")
    axes[2].set_ylabel("Components")
    axes[2].set_xlabel("Temporal dimension")
    axes[2].set_xticks([])
    axes[2].set_yticks([])

    # Visualize the learned temporal basis with heatmap
    sns.heatmap(output_hr.detach().abs().cpu().numpy().T, annot=False, cmap="viridis", cbar=True, ax=axes[3], vmin=min_val, vmax=max_val)
    axes[3].set_title("Learned Temporal Basis (HR)")
    axes[3].set_ylabel("Components")
    axes[3].set_xlabel("Temporal dimension")
    axes[3].set_xticks([])
    axes[3].set_yticks([])

    # Adjust layout for better spacing
    plt.tight_layout()
    plt.savefig(f'./exp_log/temporal_basis_down{downsampling}.png')
    plt.close()
    wandb.log({'temporal_basis_lr': [wandb.Image(f'./exp_log/temporal_basis_down{downsampling}.png', caption='Temporal Basis')]})


    ##### Learning spatial temporal coefficients with SIREN network #####
    print('Learning spatial temporal coefficients with SIREN network')
    # dataset = CardiacDataset(config)
    batch_size = 16
    coord_dim = 2

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)
    coef_model = SirenModel('hashgrid', coord_dim, 256, 2, ncomp*2, outermost_linear=True).cuda()
    # coef_model = SirenModel('lipmlp', coord_dim, 256, 2, ncomp*2, outermost_linear=True).cuda()
    # coef_model = SirenModel2(2, 256, 2, ncomp*2, outermost_linear=True, B_sigma=2*np.pi).cuda()

    ######## pretrain the coef model ########
    # interpolate the sptial coefficients
    spatial_coef = torch.tensor(spatial_coef, dtype=torch.complex64).cuda()
    nhr = 512
    spatial_coef = spatial_coef.permute(2, 0, 1).unsqueeze(1)
    spatial_coef_hr = torch.complex(
        F.interpolate(spatial_coef.real, size=(nhr, nhr), mode='bilinear', align_corners=False),
        F.interpolate(spatial_coef.imag, size=(nhr, nhr), mode='bilinear', align_corners=False)
    )

    spatial_coef_hr = spatial_coef_hr.squeeze(1).permute(1, 2, 0)   # (nhr, nhr, ncomp)
    # get the corresponding hr grid
    grid = torch.stack(torch.meshgrid(torch.linspace(-1, 1, nhr+1)[:-1], torch.linspace(-1, 1, nhr+1)[:-1], indexing='ij'), dim=-1).cuda()    # (nhr, nhr, 2)

    # train the coef model
    optimizer = torch.optim.Adam(coef_model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()
    niter = 1000
    for i in range(niter):
        optimizer.zero_grad()
        coef = coef_model(grid) # (nhr, nhr, ncomp*2)
        coef = coef.reshape(nhr, nhr, ncomp, 2)
        loss = criterion(coef, torch.view_as_real(spatial_coef_hr))
        loss.backward()
        optimizer.step()
        if i % 10 == 0:
            print(f'iter {i}, loss: {loss.item()}')
        if loss < 1e-5:
            break

    optimizer = torch.optim.Adam([
        {'params': coef_model.parameters(), 'lr':1e-4},
        {'params': temporal_model.parameters(), 'lr':1e-4}
        ], lr=1e-4)
    criterion = nn.MSELoss()

    # train the model
    nepochs = 500

    for epoch in range(nepochs):
        loss_epoch = 0
        for i, (t, roated_grid, kdata, csm) in enumerate(dataloader):
            optimizer.zero_grad()

            t = t.cuda()    # (nb,)
            roated_grid = roated_grid.cuda()    # (nb, nFE, nFE, 2)
            kdata = kdata.cuda()    # (nb, nc, nFE) 
            csm = csm.cuda()    # (nb, nc, nFE, nFE)

            # predict the image at time t
            # with torch.no_grad():
            #     t_basis = temporal_model(t[:, None])[0]    # (nb, ncomp*2)
            #     t_basis = t_basis.reshape(-1, ncomp, 2)    # (nb, ncomp, 2)
            #     t_basis = torch.view_as_complex(t_basis)    # (nb, ncomp)

            # predict the image at time t
            t_basis = temporal_model(t[:, None])    # (nb, ncomp*2)
            t_basis = t_basis.reshape(-1, ncomp, 2)    # (nb, ncomp, 2)
            t_basis = torch.view_as_complex(t_basis)    # (nb, ncomp)

            coef = coef_model(roated_grid)   # (nb, nFE, nFE, ncomp)
            coef = coef.reshape(*coef.shape[:-1], -1, 2)    # (nb, nFE, nFE, ncomp, 2)
            coef = torch.view_as_complex(coef)  # (nb, nFE, nFE, ncomp)
            # img = torch.einsum('ijkl,il->ijk', coef, t_basis * S[:ncomp][None].clone().detach())    # (nb, nFE, nFE)
            img = torch.einsum('ijkl,il->ijk', coef, t_basis)    # (nb, nFE, nFE)

            # get coil image
            coil_img = img[:, None] * csm     # (nb, nc, nFE, nFE)
            coil_img_sinogram = torch.sum(coil_img, dim=-2)    # (nb, nc, nFE)

            # go back to k-space
            coil_img_sinogram = fft1c_torch(coil_img_sinogram, dim=-1)    # (nb, nc, nFE)
            # calculate distance from the center, the last dim of coords are x and y
            dist = torch.linspace(-1, 1, kdata.shape[-1]+1, device=kdata.device)[:-1] * (nFE//2) # (nFE,)
            dist = dist[None]  # (1, nFE)
            loss = criterion(torch.view_as_real(coil_img_sinogram * (1 + dist)), torch.view_as_real(kdata * (1 + dist)))

            # reg = torch.linalg.matrix_norm(coef.permute(0,3,1,2)).mean() * 0.05
            # loss += reg

            # reg = tv(img, 1).abs().mean() + tv(img, 2).abs().mean()
            # loss += 1e-2*reg
            # kdata_sinogram = ifft1c_torch(kdata, dim=-1).detach()
            # loss = criterion(torch.view_as_real(coil_img_sinogram), torch.view_as_real(kdata_sinogram))
            
            # loss = criterion(torch.view_as_real(coil_img_sinogram), torch.view_as_real(kdata))
            loss.backward()
            optimizer.step()
            
            loss_epoch += loss.item()
        print(f'epoch {epoch}, loss: {loss_epoch/len(dataloader)}')
        wandb.log({'loss': loss_epoch/len(dataloader)})

        if epoch % 10 == 0:
            nt = 50
            # test the model on fixed grid points
            with torch.no_grad():
                nFE_recon = int(nFE * downsampling)
                grid = dataset.get_inference_grid(img_size=(nFE_recon, nFE_recon))
                # t = t_binned.clone().detach().cuda()
                t = torch.linspace(-1, 1, nt+1)[:-1].cuda()
                grid = torch.tensor(grid, dtype=torch.float32).cuda()
                coef = coef_model(grid)  # (nFE, nFE, ncomp*2)
                coef = coef.reshape(nFE_recon, nFE_recon, ncomp, 2)    # (nFE, nFE, ncomp, 2)
                coef = torch.view_as_complex(coef)          # (nFE, nFE, ncomp)
                t_basis = temporal_model(t[:, None])    # (nt, ncomp*2)
                t_basis = t_basis.reshape(nt, ncomp, 2)    # (nt, ncomp, 2)
                t_basis = torch.view_as_complex(t_basis)    # (nt, ncomp)

                # img = torch.einsum('ijl,kl->ijk', coef, t_basis * S[:ncomp][None].clone().detach())    # (nFE, nFE, nt)
                img = torch.einsum('ijl,kl->ijk', coef, t_basis)    # (nFE, nFE, nt)

                img = img.permute(2, 0, 1)    # (t, nFE, nFE)
                # img = mvs.center_crop(img, (160, 160))
                img = mvs.center_crop(img, (int(nFE_recon//osf), int(nFE_recon//osf)))
                # img /= img.abs().max()
                # img = mvs.normalize(img.abs().detach().cpu().numpy(), 0, 0.75)
                # mvs.imsave(mvs.plot_array(img), f'./exp_log/recon_epoch{epoch}.png')
                wandb.log({f'recon': ndarray2video(img, range=(0, 0.6), fps=10, format='gif')})

                # plot the coef map
                coef_map = mvs.plot_array(coef.detach().permute(2,0,1).abs().cpu().numpy())
                coef_map /= np.max(coef_map)
                coef_map = (coef_map * 255).astype(np.uint8)
                wandb.log({'coef': wandb.Image(coef_map, mode='L')})

                # plot temporal basis
                # sample more densely in the temporal domain
                nt_hr = 1000
                t_hr = torch.linspace(-1, 1, nt_hr+1)[:-1].cuda()
                output_hr = temporal_model(t_hr[:, None])
                output_hr = output_hr.reshape(nt_hr, ncomp, 2)
                output_hr = torch.view_as_complex(output_hr)
                # Create subplots
                fig, axes = plt.subplots(4, 1)

                # Visualize the original temporal basis
                sns.heatmap(temporal_basis.detach().abs().cpu().numpy().T, annot=False, cmap="viridis", cbar=True, ax=axes[0], vmin=min_val, vmax=max_val)
                axes[0].set_title("Original Temporal Basis")
                axes[0].set_ylabel("Components")
                axes[0].set_xlabel("Temporal dimension")
                axes[0].set_xticks([])
                axes[0].set_yticks([])

                # Visualize the learned temporal basis with heatmap
                sns.heatmap(output.detach().abs().cpu().numpy().T, annot=False, cmap="viridis", cbar=True, ax=axes[1], vmin=min_val, vmax=max_val)
                axes[1].set_title("Learned Temporal Basis")
                axes[1].set_ylabel("Components")
                axes[1].set_xlabel("Temporal dimension")
                axes[1].set_xticks([])
                axes[1].set_yticks([])

                # Visualize the error between the original and learned temporal basis
                sns.heatmap(np.abs(error.detach().abs().cpu().numpy()).T, annot=False, cmap="viridis", cbar=True, ax=axes[2], vmin=0, vmax=max(np.abs(min_val), max_val))
                axes[2].set_title("Error")
                axes[2].set_ylabel("Components")
                axes[2].set_xlabel("Temporal dimension")
                axes[2].set_xticks([])
                axes[2].set_yticks([])

                # Visualize the learned temporal basis with heatmap
                sns.heatmap(output_hr.detach().abs().cpu().numpy().T, annot=False, cmap="viridis", cbar=True, ax=axes[3], vmin=min_val, vmax=max_val)
                axes[3].set_title("Learned Temporal Basis (HR)")
                axes[3].set_ylabel("Components")
                axes[3].set_xlabel("Temporal dimension")
                axes[3].set_xticks([])
                axes[3].set_yticks([])

                # Adjust layout for better spacing
                plt.tight_layout()
                plt.savefig(f'./exp_log/temporal_basis_down{downsampling}.png')
                plt.close()
                wandb.log({'temporal_basis_lr': [wandb.Image(f'./exp_log/temporal_basis_down{downsampling}.png', caption='Temporal Basis')]})


@hydra.main(version_base=None, config_path='configs', config_name='config_kcl_cmr') 
# @hydra.main(version_base=None, config_path='configs', config_name='config_harvard_cmr') 
def main2(cfg):
    # load the data
    if cfg.data.dataset_name == 'kcl_cmr':
        print(f'Loading {cfg.data.dataset_name} data from {cfg.data.subject_name}')
        data_file_name = os.path.join(cfg.data.file_folder, cfg.data.subject_name, 'CINE_testrun.h5')
        coil_select = list(cfg.data.coil_select)
        nspokes_skip = cfg.data.nspokes_skip_start
        nspokes = cfg.data.nspokes_keep
        with h5py.File(data_file_name, 'r', libver='latest', swmr=True) as f:
            kdata = f['fullkdata_real'][coil_select, nspokes_skip:nspokes_skip+nspokes] + \
                    1j * f['fullkdata_imag'][coil_select, nspokes_skip:nspokes_skip+nspokes]    # (nc, nspokes, nFE)
            ktraj = f['fullkpos'][:, nspokes_skip:nspokes_skip+nspokes]    # (2, nspokes, nFE), range [-0.5, 0.5]
            csm = f['csm_real'][coil_select] + 1j * f['csm_imag'][coil_select]    # (nc, nFE, nFE)

        # prepare the data for dataset
        print('Preparing the data for dataset')
        kdata = kdata.transpose(1, 0, 2)    # (nspokes, nc, nFE)
        ktraj = ktraj.transpose(1, 2, 0)    # (nspokes, nFE, 2)
        csm = csm.transpose(0, 2, 1)    # (nc, nFE, nFE)
    
    elif cfg.data.dataset_name == 'harvard_cmr':
        print(f'Loading {cfg.data.dataset_name} data from {cfg.data.subject_name}')
        data_file_name = os.path.join(cfg.data.file_folder, cfg.data.subject_name+'.npz')

        nt = 25
        with np.load(data_file_name) as f:
            kdata = f['kdata']      # (1, nc, 1, nt*nspokes, nFE)
            ktraj = f['traj']       # (1, nt*nspokes, nFE, 2)
            csm = f['csm']          # (nc, nFE, nFE, 1)
        
        _, nc, _, ntnspokes, nFE = kdata.shape
        nspokes = ntnspokes // nt
        kdata = kdata.reshape(nc, nt, nspokes, nFE).transpose(1, 2, 0, 3)    # (nt, nspokes, nc, nFE)
        ktraj = ktraj.reshape(nt, nspokes, nFE, 2)  # (nt, nspokes, nFE, 2) 
        # ktraj = np.roll(ktraj, 1, axis=-1) # (nt, nspokes, nFE, 2)
        csm = csm.squeeze(-1)  # (nc, nFE, nFE)

        ktraj /= 2   # scale the k-space trajectory to [-0.5, 0.5]


        # # simulate continuous sampling
        # kdata = kdata.transpose(1,0,2,3).reshape(-1, nc, nFE)    # (nt*nspokes, nc, nFE)
        # ktraj = ktraj.transpose(1,0,2,3).reshape(-1, nFE, 2)    # (nt*nspokes, nFE, 2)

    else:
        raise ValueError(f'Unknown dataset name: {cfg.data.dataset_name}')
    # normalization
    ktraj *= 2*np.pi    # scale the k-space trajectory to [-pi, pi]
    csm_rss = medutils.mri.rss(csm, coil_axis=0)
    csm = np.nan_to_num(csm/csm_rss)
    kdata_sinogram = ifft1c_np(kdata, dim=-1)    # (nspokes, nc, nFE)
    kdata /= np.abs(kdata_sinogram).max()
    
    data = {
        'kdata': kdata,     # (nspokes, nc, nFE) if continuous sampling or (nt, nspokes, nc, nFE), np.complex64
        'ktraj': ktraj,     # (nspokes, nFE, 2) if continuous sampling or (nt, nspokes, nFE, 2) , np.float32, range [-pi, pi]
        'csm': csm,         # (nc, nFE, nFE), np.complex64, assuming no osf crop
    }
    reconstructor = SubspaceINRReconstructor(data, cfg)
    reconstructor.train(
        cfg.joint_training.nepochs, 
        cfg.joint_training.batch_size, 
        cfg.validation.im_size,
        cfg.validation.osf,
        cfg.validation.val_interval,
        cfg.validation.disp_range
    )



if __name__ == '__main__':
    # parser = argparse.ArgumentParser(description='Dynamic MRI Reconstruction')
    # parser.add_argument('--exp_name', '-e', type=str, default='', help='experiment name')
    # parser.add_argument('--subject_name', '-s', type=str, default='CINE_S3_GC', help='subject name')
    # # parser.add_argument('--subject_name', '-s', type=str, default='CINE_S5_rad_BB', help='subject name')
    # parser.add_argument('--config_file', '-c', type=str, default='configs/config_kcl_cmr.yaml', help='config file')
    # args = parser.parse_args()

    # main(args)
    main2()
