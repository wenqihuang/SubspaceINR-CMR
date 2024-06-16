import os 
import sys
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import torchkbnufft as tkbn
import matplotlib.pyplot as plt
import medutils.visualization as mvs
import medutils
import h5py
from typing import OrderedDict
import seaborn as sns
from scipy.interpolate import interpn

from data import CardiacDataset
from utils import compute_dcf, NUFFT, NUFFTAdjoint, fft1c_torch
from ls import TempFFTOperator, LplusS
from siren import SirenModel


def main():
    config = {
        # 'file_folder': '/home/wenqi/Data1/kcl_noncartesian/CINE/data/CINE_S3_GC',
        'file_folder': '/home/wenqi/Data1/kcl_noncartesian/CINE/data/CINE_S5_CV',
        # 'file_folder': '/home/wenqi/Data1/kcl_noncartesian/CINE/data/CINE_S3_rad_KH',
        'nspokes_keep': 800,
        'coil_select': [1,2,3,4,5,6],
    }
    ncomp = 8
    

    dataset = CardiacDataset(config)

    ##### reconstruct the image using L+S #####
    downsampling = 2
    kdata_binned, kpos_binned, csm = dataset.get_binned_kdata(bin_size=20, overlap=0.2, downampling=downsampling)   # (nbin, nc, bin_size, nFE), (nbin, 2, bin_size, nFE)
    nt, nc, nspokes, nFE = kdata_binned.shape
    csm = csm.permute(2, 0, 1)    # (nc, nx, ny)

    dcomp = compute_dcf(kpos_binned, csm.shape[-2:])    # (nt, 1, nspokes, nFE)

    kdata_binned = kdata_binned.reshape(nt, nc, nspokes*nFE)    # (nt, nc, nspokes*nFE)
    kpos_binned = kpos_binned.reshape(nt, 2, nspokes*nFE)        # (nt, 2, nspokes*nFE)

    osf = 1.6
    im_dim = int(nFE//osf)
    nufft_config = {
        'img_dim': im_dim,     # image dimension
        'osf': osf,         # oversampling factor
        'kernel_width': 3,
        'sector_width': 8,
    }

    csm = mvs.center_crop(csm, (nufft_config['img_dim'], nufft_config['img_dim']))

    # define the NUFFT operators and temporal FFT operator
    op = NUFFT(nufft_config).to('cuda')
    op_adj = NUFFTAdjoint(nufft_config).to('cuda')
    op_temp = TempFFTOperator()

    kdata_binned = kdata_binned.cuda()
    kpos_binned = kpos_binned.cuda()
    csm = csm.cuda()

    dcomp = torch.tensor(dcomp, dtype=torch.float32).cuda()

    # L+S reconstruction for low resolution data
    LS = LplusS(op=op,op_adj=op_adj, op_temp=op_temp, max_iter=15, lambda_L=0.003, lambda_S=0.003, gamma=1)
    L, S, M = LS.solve(kdata_binned*torch.sqrt(dcomp), csm, kpos_binned, dcomp)

    # visualize the low resolution image
    mvs.imsave(mvs.plot_array(M.abs().detach().cpu().numpy()), f'./exp_log/L+S_down{downsampling}.png')



    ##### extract discrete temporal basis #####
    casorati = M.reshape(nt, -1).T    # (nFE*nFE, nt)
    U, S, VH = torch.linalg.svd(casorati, full_matrices=False)

    # Visualize VH
    plt.figure(figsize=(10, 8))
    sns.heatmap(VH.detach().abs().cpu().numpy(), annot=False, cmap="viridis", cbar=True)
    plt.title("Visualization of Matrix V (Right Singular Vectors) for Simulated Dynamic MRI Data")
    plt.xlabel("Components")
    plt.ylabel("Vectors")
    plt.savefig(f'./exp_log/VH_down{downsampling}.png')

    # keep the first ncomp components
    temporal_basis = VH[:ncomp]   # (ncomp, nt)



    ##### Learn the continuous temporal basis with small SIREN network #####
    # use a small mlp to learn the temporal basis fuctions - from t to temporal basis values
    temporal_basis = temporal_basis.T
    temporal_basis = torch.tensor(temporal_basis, dtype=torch.complex64).cuda()
    temporal_model = SirenModel(1, 256, 2, ncomp*2, outermost_linear=True, B_sigma=2*np.pi).cuda()
    optimizer = torch.optim.Adam(temporal_model.parameters(), lr=1e-5)
    criterion = nn.MSELoss()
    # train the model
    niter = 300
    for i in range(niter):
        optimizer.zero_grad()
        t = torch.linspace(-1+(20*1.2/2), 1-(20*1.2/2), nt).cuda()
        output, _ = temporal_model(t[:, None])
        output = output.reshape(nt, ncomp, 2)
        loss = criterion(output, torch.view_as_real(temporal_basis))
        loss.backward()
        optimizer.step()
        if i % 10 == 0:
            print(f'iter {i}, loss: {loss.item()}')
    output = torch.view_as_complex(output)
    error = (temporal_basis - output)

    # sample more densely in the temporal domain
    nt_hr = 1000
    t_hr = torch.linspace(-1, 1, nt_hr).cuda()
    output_hr, _ = temporal_model(t_hr[:, None])
    output_hr = output_hr.reshape(nt_hr, ncomp, 2)
    output_hr = torch.view_as_complex(output_hr)

    # Create subplots
    fig, axes = plt.subplots(4, 1)

    # Compute the min and max values across all data for consistent color range
    min_val = min(temporal_basis.abs().min().item(), output.abs().min().item(), error.abs().min().item())
    max_val = max(temporal_basis.abs().max().item(), output.abs().max().item(), error.abs().max().item())

    # Visualize the original temporal basis
    sns.heatmap(temporal_basis.detach().abs().cpu().numpy(), annot=False, cmap="viridis", cbar=True, ax=axes[0], vmin=min_val, vmax=max_val)
    axes[0].set_title("Visualization of Original Temporal Basis Functions")
    axes[0].set_xlabel("Components")
    axes[0].set_ylabel("Vectors")

    # Visualize the learned temporal basis with heatmap
    sns.heatmap(output.detach().abs().cpu().numpy(), annot=False, cmap="viridis", cbar=True, ax=axes[1], vmin=min_val, vmax=max_val)
    axes[1].set_title("Visualization of Learned Temporal Basis Functions")
    axes[1].set_xlabel("Components")
    axes[1].set_ylabel("Vectors")

    # Visualize the error between the original and learned temporal basis
    sns.heatmap(np.abs(error.detach().abs().cpu().numpy()), annot=False, cmap="viridis", cbar=True, ax=axes[2], vmin=0, vmax=max(np.abs(min_val), max_val))
    axes[2].set_title("Visualization of Error Between Original and Learned Temporal Basis Functions")
    axes[2].set_xlabel("Components")
    axes[2].set_ylabel("Vectors")

    # Visualize the learned temporal basis with heatmap
    sns.heatmap(output_hr.detach().abs().cpu().numpy(), annot=False, cmap="viridis", cbar=True, ax=axes[3], vmin=min_val, vmax=max_val)
    axes[3].set_title("Visualization of Learned Temporal Basis Functions (HR)")
    axes[3].set_xlabel("Components")
    axes[3].set_ylabel("Vectors")

    # Adjust layout for better spacing
    plt.tight_layout()
    plt.savefig(f'./exp_log/temporal_basis_down{downsampling}.png', figsize=(6, 10))




    ##### Learning spatial temporal coefficients with SIREN network #####
    dataset = CardiacDataset(config)
    batch_size = 16
    coord_dim = 2

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    coef_model = SirenModel(coord_dim, 128, 2, ncomp*2, outermost_linear=True).cuda()
    optimizer = torch.optim.Adam(coef_model.parameters(), lr=1e-4)
    optimizer_t = torch.optim.Adam(temporal_model.parameters(), lr=1e-6)
    criterion = nn.MSELoss()

    # train the model
    nepochs = 10000

    for epoch in range(nepochs):
        loss_epoch = 0
        for i, (t, roated_grid, kdata, csm) in enumerate(dataloader):
            optimizer.zero_grad()
            optimizer_t.zero_grad()

            t = t.cuda()    # (nb,)
            roated_grid = roated_grid.cuda()    # (nb, nFE, nFE, 2)
            kdata = kdata.cuda()    # (nb, nc, nFE) 
            csm = csm.cuda()    # (nb, nFE, nFE, nc)

            # predict the image at time t
            # with torch.no_grad():
            #     t_basis = temporal_model(t[:, None])[0]    # (nb, ncomp*2)
            #     t_basis = t_basis.reshape(-1, ncomp, 2)    # (nb, ncomp, 2)
            #     t_basis = torch.view_as_complex(t_basis)    # (nb, ncomp)

            # predict the image at time t
            t_basis = temporal_model(t[:, None])[0]    # (nb, ncomp*2)
            t_basis = t_basis.reshape(-1, ncomp, 2)    # (nb, ncomp, 2)
            t_basis = torch.view_as_complex(t_basis)    # (nb, ncomp)

            coef, _ = coef_model(roated_grid)   # (nb, nFE, nFE, ncomp)
            coef = coef.reshape(*coef.shape[:-1], -1, 2)    # (nb, nFE, nFE, ncomp, 2)
            coef = torch.view_as_complex(coef)  # (nb, nFE, nFE, ncomp)
            img = torch.einsum('ijkl,il->ijk', coef, t_basis)    # (nb, nFE, nFE)

            # get coil image
            coil_img = img[..., None] * csm     # (nb, nFE, nFE, nc)
            
            # sinogram space    # TODO: check the dimension, -3 or -2?
            # coil_img_sinogram = torch.sum(coil_img, dim=-3)    # (nb, nFE, nc)
            coil_img_sinogram = torch.sum(coil_img, dim=-3)    # (nb, nFE, nc)
            coil_img_sinogram = coil_img_sinogram.permute(0, 2, 1)    # (nb, nc, nFE)

            # go back to k-space
            coil_img_sinogram = fft1c_torch(coil_img_sinogram, dim=-1)    # (nb, nc, nFE)
            kdata = fft1c_torch(kdata, dim=-1)    # (nb, nc, nFE)
            # calculate distance from the center, the last dim of coords are x and y
            dist = torch.linspace(-1, 1, kdata.shape[-1], device=kdata.device) * (nFE//2) # (nFE,)
            dist = dist[None]  # (1, nFE)
            loss = criterion(torch.view_as_real(coil_img_sinogram * (1 + dist)), torch.view_as_real(kdata * (1 + dist)))

            
            # loss = criterion(torch.view_as_real(coil_img_sinogram), torch.view_as_real(kdata))
            loss.backward()
            optimizer.step()
            optimizer_t.step()
            
            loss_epoch += loss.item()
        print(f'epoch {epoch}, loss: {loss_epoch/len(dataloader)}')

        if epoch % 10 == 0:
            # test the model on fixed grid points
            with torch.no_grad():
                nt = 40
                nFE_recon = nFE * downsampling
                t, grid = dataset.get_fixed_grid(img_size=(nFE_recon, nFE_recon, nt))
                t = torch.tensor(t, dtype=torch.float32).cuda()
                grid = torch.tensor(grid, dtype=torch.float32).cuda()
                coef, _ = coef_model(grid)  # (nFE, nFE, ncomp*2)
                coef = coef.reshape(nFE_recon, nFE_recon, ncomp, 2)    # (nFE, nFE, ncomp, 2)
                coef = torch.view_as_complex(coef)          # (nFE, nFE, ncomp)
                t_basis = temporal_model(t[:, None])[0]    # (nt, ncomp*2)
                t_basis = t_basis.reshape(nt, ncomp, 2)    # (nt, ncomp, 2)
                t_basis = torch.view_as_complex(t_basis)    # (nt, ncomp)

                img = torch.einsum('ijl,kl->ijk', coef, t_basis)    # (nFE, nFE, nt)

                img = img.permute(2, 0, 1)    # (t, nFE, nFE)
                # img = mvs.center_crop(img, (160, 160))
                img = mvs.center_crop(img, (int(nFE_recon//osf), int(nFE_recon//osf)))
                img /= img.abs().max()
                img = mvs.normalize(img.abs().detach().cpu().numpy(), 0, 0.75)
                mvs.imsave(mvs.plot_array(img), f'./exp_log/recon_epoch{epoch}.png')




if __name__ == '__main__':
    main()
