from time import time
from typing import List
import torch
import numpy as np
import wandb
import sys
import os
import medutils.visualization as mvs
from utils import ndarray2video
from omegaconf import open_dict
from utils import fft2c_torch, ifft2c_torch
from utils import NUFFTAdjoint, compute_dcf
import torchkbnufft as tkbn
import matplotlib
matplotlib.use('Agg')  # Use the non-interactive Agg backend
bartpath = "/home/wenqi/Projects/bart/python/"
sys.path.append(bartpath)
from bart import bart
import cfl


class NUFFTReconstructor():
    def __init__(self, data, cfg):
        r"""
        Args:
            data (dict): input data, must have keys 'kdata', 'ktraj', 'csm'
            cfg (OmegaConf): configuration object
        """
        kdata = data['kdata']   # (nspokes, nc, nFE) if not binned otherwise (nt, nspokes, nc, nFE), np.complex64
        ktraj = data['ktraj']   # (nspokes, nFE, 2) if not binned otherwise (nt, nspokes, nFE, 2), np.float32, range [-pi, pi]
        csm = data['csm']       # (nc, nFE, nFE), np.complex64, assuming no osf crop
        
        self.config = cfg
        self.device = torch.device('cuda')

        subject_name = cfg.data.subject_name

        # prepare logging and saving
        exp_id = f"{subject_name}_{cfg.method}_{cfg.comments}"
        with open_dict(cfg):
            cfg.exp_id = exp_id
        wandb.init(project=cfg.wandb.project, name=exp_id, entity=cfg.wandb.entity, config=dict(cfg))

        # prepare data
        # first we prepare the unbinned high resolution data, with csm rotation
        kdata, ktraj, csm, t_spokes = self._prepare_data(kdata, ktraj, csm)
        self.kdata = kdata  # (nSpokes, nc, nFE)
        self.ktraj = ktraj
        self.csm = csm  # (nc, nFE, nFE)
        self.t_spokes = t_spokes
        
        # prepare binned data for pre-reconstruction with iterative methods
        kdata_binned_lr, kpos_binned_lr, csm_lr, t_binned = self._prepare_binned_data(
            kdata, ktraj, csm, t_spokes, bin_size=cfg.lowres_bases.bin_size, overlap=cfg.lowres_bases.overlap)

        # define t_bined
        self.t_binned = t_binned[:, None]   # (nbins, 1)

        # reconstruct low resolution images
        recon = self._recon(kdata_binned_lr, kpos_binned_lr, csm_lr, cfg.lowres_bases.recon_iter, cfg.lowres_bases.lambda_tv)
        
        
        # log the low resolution images
        # center crop the images
        recon_vis = recon.detach().cpu().numpy()
        recon_vis = mvs.center_crop(recon_vis, cfg.validation.im_size[1:])
        wandb.log({'recon': ndarray2video(recon_vis, range=cfg.validation.disp_range, fps=10, format='gif')}, step=0)

        save_dir = f"{cfg.validation.save_dir}/{cfg.data.dataset_name}/{cfg.method}/{subject_name}"
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        save_file = os.path.join(save_dir, "recon.npy")
        self._save_results(recon, save_file)
            
    def _prepare_data(self, kdata, ktraj, csm):
        r"""
        Prepare the data for the reconstruction.
        Args:
            kdata (np.ndarray): k-space data, (nspokes, nc, nFE) or (nt, nspokes, nc, nFE), np.complex64.
            ktraj (np.ndarray): k-space trajectory, (nspokes, nFE, 2) or (nt, nspokes, nFE, 2), np.float32.
            csm (np.ndarray): coil sensitivity maps, (nc, nFE, nFE), np.complex64.
        Returns:
            kdata (torch.tensor): k-space data, (nSpokes, nc, nFE), torch.complex64.
            ktraj (torch.tensor): k-space trajectory, (nSpokes, nFE, 2), torch.float32.
            csm (torch.tensor): coil sensitivity maps, (nc, nFE, nFE), torch.complex64.
            t_spokes (torch.tensor): time for each spoke, (nSpokes,), torch.float32.
        """
        if kdata.ndim == 3:
            # unbinned data
            nspokes, nc, nFE = kdata.shape
            bin_flag = False
        elif kdata.ndim == 4:
            # binned data
            nt, nspokes_phase, nc, nFE = kdata.shape
            nspokes = nt * nspokes_phase
            # reshape to (nt*nspokes, nc, nFE) to calculate the rotation angle for each spoke
            kdata = kdata.reshape(nspokes, nc, nFE)
            ktraj = ktraj.reshape(nspokes, nFE, 2)
            bin_flag = True
        else:
            raise ValueError(f"Invalid kdata shape {kdata.shape}")

        if not bin_flag:
            # unbinned data
            t_spokes = np.linspace(-1, 1, nspokes+1)[:-1]    # (nSpokes,)
        elif bin_flag:
            # binned data
            t_phases = np.linspace(-1, 1, nt+1)[:-1]    # (nt,)
            t_spokes = np.repeat(t_phases, nspokes_phase)    # (nspokes,)

        # interpolate the coil sensitivity maps to the rotated grid
        csm = torch.tensor(csm, device=self.device, dtype=torch.complex64)  # (nc, nFE, nFE)

        # to cpu tensor
        kdata = torch.tensor(kdata, device='cpu', dtype=torch.complex64) # (nSpokes, nc, nFE)
        ktraj = torch.tensor(ktraj, device='cpu', dtype=torch.float32) # (nSpokes, nFE, 2)
        csm = csm.clone().cpu().detach()   # (nc, nFE, nFE)
        t_spokes = torch.tensor(t_spokes, device='cpu', dtype=torch.float32)   # (nSpokes,), range [-1, 1]

        return kdata, ktraj, csm, t_spokes
        

    def _prepare_binned_data(self, kdata, ktraj, csm, t_spokes, bin_size, overlap):
        r"""
        Prepare the binned data for the reconstruction.
        Args:
            kdata (torch.tensor): k-space data, (nspokes, nc, nFE), np.complex64.
            ktraj (torch.tensor): k-space trajectory, (nspokes, nFE, 2), np.float32.
            csm (torch.tensor): coil sensitivity maps, (nc, nFE, nFE), np.complex64.
            t_spokes (torch.tensor): time stamps for each spoke, (nspokes,), np.float32.
            downsample (int): downsample factor for low resolution data.
            bin_size (int): size of each bin.
            overlap (int): overlap between bins.
        Returns:
            kdata_binned_lr (torch.tensor): binned low resolution k-space data, (nbins, nc, bin_size, nFE_lr), np.complex64.
            kpos_binned_lr (torch.tensor): binned low resolution k-space trajectory, (nbins, 2, bin_size, nFE_lr), np.float32.
            csm_lr (torch.tensor): low resolution coil sensitivity maps, (nc, nFE_lr, nFE_lr), np.complex64.
            t_binned (torch.tensor): time stamps for each bin, (nbins,), np.float32.
        """
        nc, nFE = kdata.shape[-2:]
        nspokes = kdata.shape[0]

        # # keep the center part of the k-space
        # start_idx = int(nFE/2 - nFE_lr/2)
        # end_idx = int(nFE/2 + nFE_lr/2)
        # kdata_lr = kdata[..., start_idx:end_idx]     # (nspokes, nc, nFE_lr)
        # ktraj_lr = ktraj[..., start_idx:end_idx, :]  # (nspokes, nFE_lr, 2)

        # # rescale the k-space trajectory to [-pi, pi] for nufft calculation
        # ktraj_lr *= (nFE/nFE_lr)

        # generate low resolution csm
        # kcsm = fft2c_torch(csm, dim=(-2,-1))  # (nc, nFE, nFE)
        # kcsm_lr = kcsm[..., start_idx:end_idx, start_idx:end_idx]    # (nc, nFE_lr, nFE_lr)
        # csm_lr = ifft2c_torch(kcsm_lr, dim=(-2,-1))    # (nc, nFE_lr, nFE_lr)
        # TODO: image domain downsampling for csm to avoid singular points

        # bin the spokes
        indent = bin_size - overlap
        nbins = int(np.floor((nspokes - overlap) / indent))

        kdata_binned = torch.zeros((nbins, nc, bin_size, nFE), device=self.device, dtype=torch.complex64) # (nbins, nc, bin_size, nFE_lr)
        kpos_binned = torch.zeros((nbins, 2, bin_size, nFE), device=self.device, dtype=torch.float32) # (nbins, 2, bin_size, nFE_lr)
        t_binned = torch.zeros(nbins, device=self.device, dtype=torch.float32)  # (nbins,)
        for i in range(nbins):
            start = i * indent
            end = start + bin_size
            kdata_binned[i] = kdata[start:end].permute(1, 0, 2)   # (nc, nspokes, nFE_lr)
            kpos_binned[i] = ktraj[start:end].permute(2, 0, 1)    # (2, nspokes, nFE_lr)
            t_binned[i] = (t_spokes[start] + t_spokes[end-1]) / 2       # the center of bin

        return kdata_binned, kpos_binned, csm, t_binned
        

    def _recon(self, kdata_binned, kpos_binned, csm, niter, lambda_tv=0.02):
        r"""
        Reconstruct low resolution images from binned data with GRASP (with BART)
        Args:
            kdata_binned: (nbins, nc, bin_size, nFE)
            kpos_binned: (nbins, 2, bin_size, nFE), range [-pi, pi]
            csm_lr: (nc, nFE, nFE)
        Returns:
            recon_lr: reconstructed low resolution images, (nphases, nx, ny)
        """
        # prepare the data for bart
        # bart expects
        # kdata: (1, nFE, nspokes_per_frame, nc, 1, 1, 1, 1, 1, 1, nphases)
        # traj: (3, nFE, nspokes_per_frame, 1, 1, 1, 1, 1, 1, 1, nphases), 3 for x, y, z, scaled to -nFE/osf, nFE/osf
        # sens: (nx, ny, 1, nc)

        nbins, nc, bin_size, nFE = kdata_binned.shape
        
        ksp = kdata_binned.reshape(nbins, nc, -1).to(self.device) # (nbins, nc, bin_size*nFE), also (nt, nc, nspokes*nFE)
        sens = csm.to(self.device)  # (nc, nFE, nFE)
        traj = kpos_binned.reshape(nbins, 2, -1).to(self.device)  # (nbins, 2, bin_size*nFE)
        dcomp = tkbn.calc_density_compensation_function(ktraj=traj, im_size=(nFE, nFE), num_iterations=5)

        
        nufft_config = {
            'img_dim': 256,
            'osf': 1,
            'kernel_width': 3,
            'sector_width': 8,
        }
        nufftadj_op = NUFFTAdjoint(nufft_config).to(self.device)

        recon = nufftadj_op(ksp*torch.sqrt(dcomp), sens, traj, dcomp)
        recon = recon.squeeze()  # (nphases, nx, ny)

        # ksp = kdata_binned.permute(3, 2, 1, 0)   # (nFE, bin_size, nc, nbins)
        # ksp = ksp[None,:,:,:,None,None,None,None,None,None,:]  # (1, nFE, bin_size, nc, 1, 1, 1, 1, 1, 1, nbins)
        # ksp = ksp.detach().cpu().numpy()

        # traj = kpos_binned * (nFE / torch.pi / 2)     # kpos range [-nFE//2, nFE//2] for bart reconstruction
        # traj = traj.permute(1, 3, 2, 0)   # (2, nFE, bin_size, nbins)
        # traj = torch.cat([traj, torch.zeros_like(traj[0:1])], dim=0)  # (3, nFE, bin_size, nbins)
        # traj = traj[:,:,:,None,None,None,None,None,None,None,:] # (3, nFE, bin_size, 1, 1, 1, 1, 1, 1, 1, nbins)
        # traj = traj.detach().cpu().numpy()

        # sens = csm.permute(1, 2, 0)    # (nFE, nFE, nc)
        # # sens = sens[:,:,None,:]  # (nFE, nFE, 1, nc)
        # sens = sens[...,None]  # (nFE, nFE, nc, 1)
        # sens = sens.detach().cpu().numpy()

        
        # recon = recon.permute(2, 0, 1)     # (nphases, nx, ny)

        # recon = mvs.center_crop(recon, (160, 160))  # (nphases, 160, 160)

        return recon
    
    def _save_results(self, recon, save_dir):
        r"""
        Save the results to the checkpoint.
        """
        np.save(save_dir, recon.detach().cpu().numpy())
                
  
            