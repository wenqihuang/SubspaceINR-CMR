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
import wandb
import torch.nn.functional as F
from scipy.interpolate import make_interp_spline
import hydra
from omegaconf import DictConfig, OmegaConf
from models.subspace_inr import SubspaceINRReconstructor
from models.grasp import GRASPReconstructor
from models.nufft import NUFFTReconstructor
import scipy.io as scio
import matplotlib
matplotlib.use('Agg')


# @hydra.main(version_base=None, config_path='configs', config_name='config_kcl_cmr_nufft') 
# @hydra.main(version_base=None, config_path='configs', config_name='config_kcl_cmr_grasp') 
@hydra.main(version_base=None, config_path='configs', config_name='config_kcl_cmr_subspace_inr') 
# @hydra.main(version_base=None, config_path='configs', config_name='config_harvard_cmr') 
def main(cfg):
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
    if cfg.method == 'subspace_inr':
        reconstructor = SubspaceINRReconstructor(data, cfg, test=True)
        # reconstructor.run(cfg.training.jointtrain, cfg.validation)
        # reconstructor._load_model('checkpoints/kcl_cmr/subspace_inr/CINE_S5_rad_AA/checkpoint_90.pt')
        reconstructor.load_and_validate(f'checkpoints/kcl_cmr/subspace_inr_good/{cfg.data.subject_name}/checkpoint_150.pt', cfg.validation)
    else:
        raise ValueError(f'Unknown method: {cfg.method}')


if __name__ == '__main__':
    main()
