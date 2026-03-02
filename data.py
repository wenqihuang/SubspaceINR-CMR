from torch.utils.data import Dataset
import torch
import numpy as np
import medutils
import h5py
from scipy.interpolate import interpn
from utils import ifft1c_np, fft2c_torch, ifft2c_torch
import torch.nn.functional as F


class DynamicMRIDataset(Dataset):
    def __init__(self, kdata, ktraj, csm, config):
        r"""
        Dynamic MRI dataset for training the dynamic MRI reconstruction model.
        Args:
            kdata (torch.Tensor): k-space data, shape (nSpokes, nc, nFE)
            ktraj (torch.Tensor): k-space trajectory, shape (nSpokes, nFE, 2), range [-pi, pi]
            csm (torch.Tensor): coil sensitivity maps, shape (nc, nFE, nFE)
            config (dict): configuration for the dataset
        """
        self.kdata = kdata
        self.ktraj = ktraj
        self.csm = csm
        nspokes, nc, nFE = kdata.shape

        # generate a standard HR meshgrid with range [-1, 1]
        x = np.linspace(-1, 1, nFE)
        y = np.linspace(-1, 1, nFE)
        grid = np.stack(np.meshgrid(x, y, indexing='ij'), axis=-1)  # (nFE, nFE, 2)
        t_spokes = np.linspace(-1, 1, nspokes)    # (nSpokes,)

        # calculate the rotation angle for each spoke
        theta = np.arctan2(ktraj[:,0,1], ktraj[:,0,0])     # (nSpokes,)    # NOTE: the kpos x and y are swapped or not?
        theta += np.pi/2    # rotate the grid by 90 degrees to get the vertical direction

        # generate rotation matrix for each spoke
        cos_theta = np.cos(theta)  # (nSpokes,)
        sin_theta = np.sin(theta)  # (nSpokes,)
        RotMat = np.zeros((len(theta), 2, 2))  # (nSpokes, 2, 2)
        RotMat[:, 0, 0] = cos_theta
        RotMat[:, 0, 1] = -sin_theta
        RotMat[:, 1, 0] = sin_theta
        RotMat[:, 1, 1] = cos_theta

        # generate rotated meshgrid for each spoke
        flatten_grid = np.reshape(grid, (nFE*nFE, 2))    # (nFE*nFE, 2)
        rotated_grid = np.einsum('ijk,lk->ilj', RotMat, flatten_grid)  # (nSpokes, nFE*nFE, 2)
        rotated_grid = np.reshape(rotated_grid, (nspokes, nFE, nFE, 2))      # (nSpokes, nFE, nFE, 2)

        # interpolate the coil sensitivity maps to the rotated grid
        rotated_grid = torch.tensor(rotated_grid, device='cuda', dtype=torch.float32)   # shape: (nSpokes, nFE, nFE, 2)
        csm = torch.tensor(csm, device='cuda', dtype=torch.complex64) # shape: (nc, nFE, nFE)

        csm_real = csm.real[None].expand((nspokes, -1, -1, -1))   # (nSpokes, nc, nFE, nFE)
        csm_imag = csm.imag[None].expand((nspokes, -1, -1, -1))   # (nSpokes, nc, nFE, nFE)

        csm_real_interpolated = torch.zeros((nspokes, nc, nFE, nFE), device='cuda', dtype=torch.float32)
        csm_imag_interpolated = torch.zeros((nspokes, nc, nFE, nFE), device='cuda', dtype=torch.float32)

        # NOTE: switch the x and y axis is necessary when defination of the grid is different from the image
        rotated_grid_interp = rotated_grid[..., [1, 0]]    # (nSpokes, nFE, nFE, 2)

        csm_real_interpolated = F.grid_sample(csm_real, rotated_grid_interp, mode='bilinear', align_corners=False)
        csm_imag_interpolated = F.grid_sample(csm_imag, rotated_grid_interp, mode='bilinear', align_corners=False)
        csm_interpolated = torch.complex(csm_real_interpolated, csm_imag_interpolated)  # (nSpokes, nc, nFE, nFE)

        # prepare the data for training
        self.rotated_grid = rotated_grid.clone().cpu().detach()  # (nSpokes, nFE, nFE, 2)
        self.kdata = torch.tensor(kdata, device='cpu', dtype=torch.complex64)  # (nSpokes, nc, nFE)
        self.ktraj = torch.tensor(ktraj, device='cpu', dtype=torch.float32)    # (nSpokes, nFE, 2)
        self.csm = csm.clone().cpu().detach()      # (nc, nFE, nFE)
        self.csm_interpolated = csm_interpolated.clone().cpu().detach()  # (nSpokes, nc, nFE, nFE)
        self.t_spokes = torch.tensor(t_spokes, device='cpu', dtype=torch.float32)            # (nSpokes,)
        self.grid = torch.tensor(grid, device='cpu', dtype=torch.float32)      # (nFE, nFE, 2)


    def __len__(self):
        return self.kdata.shape[0]
    
    
    def __getitem__(self, idx):
        t = self.t_spokes[idx]  # (1,)
        rotated_grid_t = self.rotated_grid[idx] # (nFE, nFE, 2)
        kspoke_t = self.kdata[idx] # (nc, nFE)
        csm_interpolated_t = self.csm_interpolated[idx] # (nc, nFE, nFE)

        return t, rotated_grid_t, kspoke_t, csm_interpolated_t
    
    
    def get_binned_data(self, bin_size=16, overlap=0.5, downampling=2.5):
        r"""
        Binned the data for non-inr reconstruction methods
        Args:
            bin_size (int): the number of spokes in each bin
            overlap (float): the overlap ratio between two adjacent bins
            downampling (float): the downampling ratio for low-resolution reconstruction. set to 1 for full resolution
        """
        nc, nFE = self.kdata.shape[-2:]
        
        if downampling > 1:
            nFE_lr = int(nFE / downampling)
            # downsample the data along the spokes, keeping the center of the k-space
            kdata = self.kdata[..., nFE//2-nFE_lr//2:nFE//2+nFE_lr//2]        # (nSpokes, nc, nFE_lr)
            ktraj = self.ktraj[..., nFE//2-nFE_lr//2:nFE//2+nFE_lr//2, :]     # (nSpokes, nFE_lr, 2)

            # rescale the k-space trajectory to 
            ktraj *= (nFE / nFE_lr)

            # generate the low resolution coil sensitivity maps
            k_csm = fft2c_torch(self.csm, dim=(-2, -1)) # (nc, nFE, nFE)
            k_csm = k_csm[:, nFE//2-nFE_lr//2:nFE//2+nFE_lr//2, nFE//2-nFE_lr//2:nFE//2+nFE_lr//2]  # (nc, nFE_lr, nFE_lr)
            csm = ifft2c_torch(k_csm, dim=(-2, -1))     # (nc, nFE_lr, nFE_lr)
        else:
            kdata = self.kdata
            ktraj = self.ktraj
            csm = self.csm
            nFE_lr = nFE

        indent = bin_size - int(bin_size * overlap)
        nbin = int(np.floor((self.kdata.shape[0] - bin_size * overlap - 1) / indent))

        # bin the data every `bin_size` spokes
        # TODO: check the zero padding of last bin if the number of spokes is not divisible by `bin_size`
        kdata_binned = torch.zeros((nbin, nc, bin_size, nFE_lr), dtype=torch.complex64)  # (nbin, nc, bin_size, nFE_lr)
        ktraj_binned = torch.zeros((nbin, 2, bin_size, nFE_lr), dtype=torch.float32)      # (nbin, 2, bin_size, nFE_lr)
        t_binned = torch.zeros(nbin, dtype=torch.float32)    # (nbin,)
        for i in range(nbin):
            start_idx = i * indent
            end_idx = i * indent + bin_size
            kdata_binned[i] = kdata[start_idx:end_idx].permute(1, 0, 2)     # (nc, bin_size, nFE_lr)
            ktraj_binned[i] = ktraj[start_idx:end_idx].permute(2, 0, 1)       # (2, bin_size, nFE_lr)
            t_binned[i] = (self.t_spokes[start_idx] + self.t_spokes[end_idx - 1]) / 2

        return kdata_binned, ktraj_binned, csm, t_binned


    def get_inference_grid(self, img_size=(256, 256)):
        r""" 
        Generate a fixed grid for inference
        Args:
            img_size (tuple): the size of the image, (nx, ny, nt)
        """
        nx, ny = img_size
        x = np.linspace(-1, 1, nx)
        y = np.linspace(-1, 1, ny)
        grid = np.stack(np.meshgrid(x, y, indexing='ij'), axis=-1)        # (nx, ny, 2)

        return grid
