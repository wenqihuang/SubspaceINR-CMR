from torch.utils.data import Dataset
import torch
import numpy as np
import medutils
import h5py
from scipy.interpolate import interpn
from utils import ifft1c_np, fft2c_torch, ifft2c_torch
import torch.nn.functional as F


class CardiacDataset(Dataset):
    def __init__(self, config):
        file_folder = config['file_folder']
        nspokes_keep = config['nspokes_keep']
        coil_select = config['coil_select']
        case_name = file_folder.split('/')[-1]
        h5_data = h5py.File(f'{file_folder}/CINE_testrun.h5', 'r', libver='latest', swmr=True)

        # load coil sensitivity maps (`csm`)
        csm = h5_data['csm_real'][coil_select] + 1j*h5_data['csm_imag'][coil_select]

        # `full_kdata` is the continously acquired k-space data
        full_kdata = h5_data['fullkdata_real'][coil_select] + 1j * h5_data['fullkdata_imag'][coil_select]
        # `full_kpos` contains the position of the spokes in the k-space, i.e., trajectory
        full_kpos = h5_data['fullkpos'][()] * 2 * np.pi # (2, nspokes, nFE), range [-pi, pi]

        # prepare the sensitivity maps
        csm_rss = medutils.mri.rss(csm, coil_axis=0)
        csm = np.nan_to_num(csm/csm_rss)

        # k-space dimensions
        self.csm = csm
        nc, n_total_spokes, nFE = full_kdata.shape

        # keep a subset of the k-space data
        self.kdata = full_kdata[:, -nspokes_keep:, :]   # keep the last `nspokes_keep` spokes, (nc, nspokes_keep, nFE)
        self.kpos = full_kpos[:, -nspokes_keep:, :]        # keep the last `nspokes_keep` spokes, (2, nspokes_keep, nFE)
        
        # convert spokes to sinogram space
        self.kdata_sinogram = ifft1c_np(self.kdata, dim=-1)  # (nc, nspokes_keep, nFE)

        # normalize the data
        self.kdata_sinogram = self.kdata_sinogram / np.max(np.abs(self.kdata_sinogram))
        self.kdata = self.kdata / np.max(np.abs(self.kdata_sinogram))

        # generate a standard HR meshgrid with range [-1, 1]
        x = np.linspace(-1, 1, nFE)
        y = np.linspace(-1, 1, nFE)
        grid = np.stack(np.meshgrid(x, y, indexing='ij'))  # (2, nFE, nFE)
        self.grid = grid

        # calculate the rotation angle for each spoke
        # NOTE arctan2 takes (y, x) as input 
        theta = np.arctan2(self.kpos[1, :, 0], self.kpos[0, :, 0])     # (nspokes_keep,)    # NOTE: the kpos x and y are swapped or not?
        theta += np.pi/2
        
        # generate rotation matrix for each spoke
        cos_theta = np.cos(theta)  # (nspokes_keep,)
        sin_theta = np.sin(theta)  # (nspokes_keep,)
        RotMat = np.zeros((len(theta), 2, 2))  # (nspokes_keep, 2, 2)

        RotMat[:, 0, 0] = cos_theta
        RotMat[:, 0, 1] = -sin_theta
        RotMat[:, 1, 0] = sin_theta
        RotMat[:, 1, 1] = cos_theta

        # generate rotated meshgrid for each spoke
        # TODO: check the correctness of the rotation matrix
        flatten_grid = np.reshape(grid, (2, -1))    # (2, nFE*nFE)
        self.flatten_grid = flatten_grid
        # TODO: check the matrix multiplication
        self.rotated_grid = np.einsum('ijk,kl->ijl', RotMat, flatten_grid)  # (nspokes_keep, 2, nFE*nFE)
        self.rotated_grid = self.rotated_grid.transpose(1, 2, 0)    # (2, nFE*nFE, nspokes_keep)
        self.rotated_grid = np.reshape(self.rotated_grid, (2, nFE, nFE, nspokes_keep))      # (2, nFE, nFE, nspokes_keep)


        # interpolate the coil sensitivity maps to the rotated grid
        rotated_grid = torch.tensor(self.rotated_grid, device='cuda', dtype=torch.float32)  # shape: (2, nFE, nFE, nspokes_keep)
        csm_original = torch.tensor(self.csm, device='cuda', dtype=torch.complex64)[None]  # shape: (1, nc, nFE, nFE)

        csm_original_real = csm_original.real.expand((nspokes_keep, -1, -1, -1))   # (nspokes_keep, nc, nFE, nFE)
        csm_original_imag = csm_original.imag.expand((nspokes_keep, -1, -1, -1))   # (1, nc, nFE, nFE)

        points_interp = rotated_grid.permute(3, 0, 1, 2) # (nspokes_keep, 2, nFE, nFE)

        csm_interpolated_real = torch.zeros((nspokes_keep, nc, nFE, nFE), device='cuda', dtype=torch.float32)
        csm_interpolated_imag = torch.zeros((nspokes_keep, nc, nFE, nFE), device='cuda', dtype=torch.float32)

        points_interp = points_interp.permute(0, 2, 3, 1)  # (nspokes_keep, nFE, nFE, 2)
        # NOTE: switch the x and y axis is necessary when defination of the grid is different from the image
        points_interp = points_interp[..., [1, 0]]  # (nspokes_keep, nFE, nFE, 2)
        csm_interpolated_real = F.grid_sample(csm_original_real, points_interp, mode='bilinear', align_corners=False)
        csm_interpolated_imag = F.grid_sample(csm_original_imag, points_interp, mode='bilinear', align_corners=False)

        csm_interpolated = torch.complex(csm_interpolated_real, csm_interpolated_imag)  # (nspokes_keep, nc, nFE, nFE)
        self.csm_interpolated = csm_interpolated.permute(0, 2, 3, 1).cpu().numpy()  # shape: (nspokes_keep, nFE, nFE, nc)


        # points = (x, y)
        # points_interp = np.transpose(self.rotated_grid, (3, 1, 2, 0)) # (nspokes_keep, nFE, nFE, 2)
        # csm_orignal = np.transpose(self.csm, (1,2,0)) # (nFE, nFE, nc)
        # csm_interpolated = np.zeros((nspokes_keep, nFE, nFE, nc), dtype=np.complex64)
        # for i in range(nspokes_keep):
        #     csm_interpolated[i] = interpn(points, csm_orignal, points_interp[i], method='linear', fill_value=0, bounds_error=False)
        # self.csm_interpolated = csm_interpolated    # (nspokes_keep, nFE, nFE, nc)

        # permute the dimensions of the data
        self.kdata = np.transpose(self.kdata, (1, 0, 2))    # (nspokes_keep, nc, nFE)
        self.kdata_sinogram = np.transpose(self.kdata_sinogram, (1, 0, 2))    # (nspokes_keep, nc, nFE)
        self.rotated_grid = np.transpose(self.rotated_grid, (3, 1, 2, 0))    # (nspokes_keep, nFE, nFE, 2)
        self.t = np.linspace(-1, 1, nspokes_keep)    # (nspokes_keep,)
        self.grid = np.transpose(grid, (1, 2, 0))    # (nFE, nFE, 2)
        self.csm = np.transpose(csm, (1, 2, 0))      # (nFE, nFE, nc)
        self.kpos = np.transpose(self.kpos, (1, 2, 0))   # (nspokes_keep, nFE, 2)

        # to torch tensor
        self.kdata = torch.tensor(self.kdata, dtype=torch.complex64)                    # (nspokes_keep, nc, nFE)
        self.kdata_sinogram = torch.tensor(self.kdata_sinogram, dtype=torch.complex64)  # (nspokes_keep, nc, nFE)
        self.rotated_grid = torch.tensor(self.rotated_grid, dtype=torch.float32)        # (nspokes_keep, nFE, nFE, 2)
        self.csm_interpolated = torch.tensor(self.csm_interpolated, dtype=torch.complex64)  # (nspokes_keep, nFE, nFE, nc)
        self.t = torch.tensor(self.t, dtype=torch.float32)              # (nspokes_keep,)
        self.grid = torch.tensor(self.grid, dtype=torch.float32)
        self.grid = self.grid[None].expand(nspokes_keep, -1, -1, -1)    # (nspokes_keep, nFE, nFE, 2)
        self.csm = torch.tensor(self.csm, dtype=torch.complex64)        # (nFE, nFE, nc)
        self.kpos = torch.tensor(self.kpos, dtype=torch.float32)        # (nspokes_keep, nFE, 2)

    def __len__(self):
        return self.kdata.shape[0]
    
    def __getitem__(self, idx):
        t = self.t[idx]   # (1,)
        rotated_grid_t = self.rotated_grid[idx] # (nFE, nFE, 2)
        kdata_sinogram_t = self.kdata_sinogram[idx] # (nc, nFE)
        csm_interpolated = self.csm_interpolated[idx] # (nFE, nFE, nc)

        return t, rotated_grid_t, kdata_sinogram_t, csm_interpolated
    
    def get_csm(self):
        return self.csm   # (nFE, nFE, nc)
    
    def get_fixed_grid(self, img_size=(256, 256, 20)):
        nx, ny, nt = img_size
        t = np.linspace(-1, 1, nt)   # (nt,)
        x = np.linspace(-1, 1, nx)
        y = np.linspace(-1, 1, ny)
        grid = np.stack(np.meshgrid(x, y, indexing='ij'), -1)        # (nx, ny, 2)

        return t, grid
    
    def get_binned_kdata(self, bin_size=16, overlap=0.5, downampling=2.5):
        kdata = self.kdata      # (nspokes_keep, nc, nFE_orginal)
        kpos = self.kpos        # (nspokes_keep, nFE_original, 2)

        # downsample the data along the spokes, keeping the center of the k-space
        nFE_original = kdata.shape[-1]
        nFE = int(kdata.shape[-1] / downampling)
        kdata = kdata[..., nFE_original//2-nFE//2:nFE_original//2+nFE//2]   # (nspokes_keep, nc, nFE)
        kpos = kpos[..., nFE_original//2-nFE//2:nFE_original//2+nFE//2, :]     # (nspokes_keep, nFE, 2)

        kpos *= (nFE_original / nFE)

        k_csm = fft2c_torch(self.csm, dim=(0, 1))  # (nFE, nFE, nc)
        k_csm = k_csm[nFE_original//2-nFE//2:nFE_original//2+nFE//2, nFE_original//2-nFE//2:nFE_original//2+nFE//2, :]  # (nFE, nFE, nc)
        csm = ifft2c_torch(k_csm, dim=(0, 1))  # (nFE, nFE, nc)

        nspokes_keep, nc, nFE = kdata.shape

        indent = bin_size - int(bin_size * overlap)
        nbin = nspokes_keep // indent

        # bin the data every `bin_size` spokes
        nbin = nspokes_keep // bin_size
        kdata_binned = torch.zeros(nbin, nc, bin_size, nFE, dtype=torch.complex64)  # (nbin, nc, bin_size, nFE)
        kpos_binned = torch.zeros(nbin, 2, bin_size, nFE, dtype=torch.float32)      # (nbin, 2, bin_size, nFE)
        for i in range(nbin):
            kdata_binned[i] = kdata[i*indent:i*indent+bin_size].permute(1, 0, 2)     # (nc, bin_size, nFE)
            kpos_binned[i] = kpos[i*indent:i*indent+bin_size].permute(2, 0, 1)       # (2, bin_size, nFE)

        return kdata_binned, kpos_binned, csm