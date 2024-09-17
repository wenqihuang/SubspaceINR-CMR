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
from siren import SirenModel, SirenModel2, SimpleCNN
import wandb
import torch.nn.functional as F
from mrirecon.algorithms.xdgrasp import XDGRASP
from mrirecon.utils.tv_ops import tv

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
    # wandb.init(project='SubspaceINR', name=exp_id, config=config, entity=config['wandb_entity'])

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

    # get the binned data
    kdata_binned, kpos_binned, csm, t_binned, static_img, rotated_grid_binned, csm_interp_binned = dataset.get_binned_data(bin_size=20, overlap=0.2, downampling=downsampling)
    static_img = dataset.static_img.cuda()     # (1, 1, nFE, nFE)
    static_img_lr = static_img_lr.cuda()
    rotated_grid_binned = rotated_grid_binned.cuda()
    csm_interp_binned = csm_interp_binned.cuda()

    

    
    


