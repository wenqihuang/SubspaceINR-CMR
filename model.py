import math
from time import time
from typing import List
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import wandb
import os
import sys
from utils import ndarray2video
import medutils.visualization as mvs
import matplotlib.pyplot as plt
import tinycudann as tcnn
from omegaconf import open_dict
from utils import fft2c_torch, ifft2c_torch, fft1c_torch, ifft1c_torch
import matplotlib
matplotlib.use('Agg')  # Use the non-interactive Agg backend
bartpath = "/home/wenqi/Projects/bart/python/"
sys.path.append(bartpath)
from bart import bart
import cfl


class WeightedKSpaceMSELoss(nn.Module):
    def __init__(self, nFE, device='cuda'):
        super(WeightedKSpaceMSELoss, self).__init__()
        # calculate distance from the center, the last dim of coords are x and y
        dist = torch.linspace(-1, 1, nFE+1, requires_grad=False, device=device)[:-1] * (nFE//2) # (nFE,)
        self.weight = dist[None] + 1  # (1, nFE)
        self.mse = nn.MSELoss()


    def forward(self, img_pred, kspoke, csm):
        coil_img = img_pred[:, None] * csm     # (nb, nc, nFE, nFE)
        coil_img_sinogram = torch.sum(coil_img, dim=-2)    # (nb, nc, nFE)
        # go back to k-space
        coil_img_sinogram_k = fft1c_torch(coil_img_sinogram, dim=-1, norm='forward')    # (nb, nc, nFE), no normalization
        loss = self.mse(torch.view_as_real(coil_img_sinogram_k * self.weight.detach()), torch.view_as_real(kspoke * self.weight.detach()))
        return loss


class SinogramMSELoss(nn.Module):
    def __init__(self):
        super(SinogramMSELoss, self).__init__()
        self.mse = nn.MSELoss()
    
    def forward(self, img_pred, kspoke, csm):
        coil_img = img_pred[:, None] * csm     # (nb, nc, nFE, nFE)
        coil_img_sinogram = torch.sum(coil_img, dim=-2)    # (nb, nc, nFE)
        k_sinogram = ifft1c_torch(kspoke, dim=-1, norm='forward')    # (nb, nc, nFE)
        loss = self.mse(torch.view_as_real(coil_img_sinogram), torch.view_as_real(k_sinogram))
        return loss


class CMSELoss(nn.Module):
    def __init__(self):
        super(CMSELoss, self).__init__()
        self.mse = nn.MSELoss()
    
    def forward(self, pred, target):
        return self.mse(torch.view_as_real(pred), torch.view_as_real(target))
    

class CL1Loss(nn.Module):
    def __init__(self):
        super(CL1Loss, self).__init__()
        self.l1 = nn.L1Loss()
    
    def forward(self, pred, target):
        return self.l1(torch.view_as_real(pred), torch.view_as_real(target))


class TVBasesRegularizer(nn.Module):
    def __init__(self, weight, device='cuda'):
        super(TVBasesRegularizer, self).__init__()
        self.weight = weight
    
    def forward(self, x):
        """
        Forward pass to compute TV regularization.

        Args:
            x (torch.Tensor): Input tensor.
                - 4D: (batch_size, nx, ny, ncomp) for 2D data
                - 3D: (batch_size, nt, ncomp) for 1D data

        Returns:
            torch.Tensor: TV regularization per sample and per component.
                          Shape:
                            - (batch_size, ncomp) for both 2D and 1D inputs
        """
        x = x.abs()
        eps = 1e-8
        if x.dim() == 4:
            # 2D Total Variation
            # x: (batch_size, nx, ny, ncomp)

            # normalize for each component
            # x /= (x.view(-1, x.shape[-1]).max(dim=0)[0].view(1, 1, 1, -1) + eps)    # (batch, nx, ny, ncomp)
            
            # Compute differences along the x-axis (horizontal)
            diff_x = torch.abs(x[:, 1:, :, :] - x[:, :-1, :, :])  # Shape: (batch, nx-1, ny, ncomp)
            
            # Compute differences along the y-axis (vertical)
            diff_y = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])  # Shape: (batch, nx, ny-1, ncomp)
            
            # Sum the differences over spatial dimensions (nx and ny)
            tv_x = torch.sum(diff_x, dim=(1, 2))  # Shape: (batch, ncomp)
            tv_y = torch.sum(diff_y, dim=(1, 2))  # Shape: (batch, ncomp)
            
            # Total TV is the sum of horizontal and vertical TV
            tv = tv_x + tv_y  # Shape: (batch, ncomp)
        
        elif x.dim() == 3:
            # 1D Total Variation
            # x: (batch_size, nt, ncomp)

            # normalize for each component
            # x /= (x.view(-1, x.shape[-1]).max(dim=0)[0].view(1, 1, -1) + eps)   # (batch, nt, ncomp)
            
            # Compute differences along the temporal axis
            diff_t = torch.abs(x[:, 1:, :] - x[:, :-1, :])  # Shape: (batch, nt-1, ncomp)
            
            # Sum the differences over the temporal dimension (nt)
            tv = torch.sum(diff_t, dim=1)  # Shape: (batch, ncomp)
        
        else:
            raise ValueError("Input tensor must have 3 (1D) or 4 (2D) dimensions.")
        
        return tv.mean() * self.weight

class NoneRegularizer(nn.Module):
    def __init__(self):
        super(NoneRegularizer, self).__init__()
    
    def forward(self, x):
        return 0

class NoneEncoder(nn.Module):
    def __init__(self, in_dim):
        super(NoneEncoder, self).__init__()
        self.output_dim = in_dim

    def forward(self, x):
        return x


class FourierEncoder(nn.Module):
    def __init__(self, in_dim, feature_dim, B_sigma=10*np.pi):
        super(FourierEncoder, self).__init__()
        B = torch.randn((in_dim, feature_dim//2), dtype=torch.float32) * B_sigma
        self.register_buffer('B', B)
        self.output_dim = feature_dim

    def forward(self, x):
        features = torch.cat([torch.sin(x @ self.B),
                              torch.cos(x @ self.B)] , dim=-1)  # (..., feature_dim)
        return features


class HashgridEncoder(nn.Module):
    def __init__(
        self,
        dim: int,
        n_levels: int = 16,
        n_features_per_level: int = 2,
        log2_hashmap_size: int = 15,
        base_resolution: int = 16,
        finest_resolution: int = 512,
    ):
        """NVidia's hash grid encoding
        https://nvlabs.github.io/instant-ngp/

        The output dimensions is `n_levels` * `n_features_per_level`,
        or your can simply access `model.output_dim` to get the output dimensions

        Args:
        dim (int): input dimensions, supports at most 7D data.
        n_levels (int, optional): number of grid levels. Defaults to 16.
        n_features_per_level (int, optional): number of features per grid level.
            Defaults to 2.
        log2_hashmap_size (int, optional): maximum size of the hashmap of each
            level in log2 scale. According to the paper, this value can be set to
            14 ~ 24 depending on your problem size. Defaults to 15.
        base_resolution (int, optional): coarsest grid resolution. Defaults to 16.
        finest_resolution (int, optional): finest grid resolution. According to
            the paper, this value can be set to 512 ~ 524288. Defaults to 512.
        """
        super().__init__()
        self.dim = dim
        self.n_levels = n_levels
        self.n_features_per_level = n_features_per_level
        self.log2_hashmap_size = log2_hashmap_size
        self.base_resolution = base_resolution
        self.finest_resolution = finest_resolution

        # from paper eq (3)
        b = math.exp((math.log(finest_resolution) - math.log(base_resolution))/(n_levels-1))

        levels = []
        for level_idx in range(n_levels):
            resolution = math.floor(base_resolution * (b ** level_idx))
            hashmap_size = min(resolution ** dim, 2 ** log2_hashmap_size)
            levels.append(_HashGrid(
                dim = dim,
                n_features = n_features_per_level,
                hashmap_size = hashmap_size,
                resolution = resolution
            ))
        self.levels = nn.ModuleList(levels)

        self.input_dim = dim
        self.output_dim = n_levels * n_features_per_level

    def forward(self, x: torch.Tensor):
        # NOTE: change range from [-1, 1] to [0, 1]
        x = (x / np.sqrt(2) + 1) / 2
        return torch.cat([level(x) for level in self.levels], dim=-1)
    
@torch.no_grad()
def fast_hash(ind: torch.Tensor, primes: torch.Tensor, hashmap_size: int):
    """Hashing function from:
    https://github.com/NVlabs/tiny-cuda-nn/blob/master/include/tiny-cuda-nn/encodings/grid.h#L76-L92
    """
    d = ind.shape[-1]
    ind = (ind * primes[:d]) & 0xffffffff  # uint32
    for i in range(1, d):
        ind[..., 0] ^= ind[..., i]
    return ind[..., 0] % hashmap_size


PRIMES = [1, 2654435761, 805459861, 3674653429, 2097192037, 1434869437, 2165219737]

class _HashGrid(nn.Module):
    def __init__(
        self,
        dim: int,
        n_features: int,
        hashmap_size: int,
        resolution: float
    ):
        super().__init__()
        self.dim = dim
        self.n_features = n_features
        self.hashmap_size = hashmap_size
        self.resolution = resolution

        # you can add more primes for supporting more dimensions
        assert self.dim <= len(PRIMES), \
        f"HashGrid only supports < {len(PRIMES)}-D inputs"

        # create look-up table
        self.embedding = nn.Embedding(hashmap_size, n_features)
        nn.init.uniform_(self.embedding.weight, a=-0.0001, b=0.0001)

        primes = torch.tensor(PRIMES, dtype=torch.int64)
        self.register_buffer('primes', primes, persistent=False)

        # create interpolation binary mask
        n_neigs = 1 << self.dim
        neigs = np.arange(n_neigs, dtype=np.int64).reshape((-1, 1))
        dims = np.arange(self.dim, dtype=np.int64).reshape((1, -1))
        bin_mask = torch.tensor(neigs & (1 << dims) == 0, dtype=bool) # (neig, dim)
        self.register_buffer('bin_mask', bin_mask, persistent=False)

    def forward(self, x: torch.Tensor):
        # x: (b..., dim), torch.float32, range: [0, 1]
        bdims = len(x.shape[:-1])
        x = x * self.resolution
        xi = x.long()
        xf = x - xi.float().detach()
        xi = xi.unsqueeze(dim=-2) # (b..., 1, dim)
        xf = xf.unsqueeze(dim=-2) # (b..., 1, dim)
        # to match the input batch shape
        bin_mask = self.bin_mask.reshape((1,)*bdims + self.bin_mask.shape) # (1..., neig, dim)
        # get neighbors' indices and weights on each dim
        inds = torch.where(bin_mask, xi, xi+1) # (b..., neig, dim)
        ws = torch.where(bin_mask, 1-xf, xf) # (b...., neig, dim)
        # aggregate nehgibors' interp weights
        w = ws.prod(dim=-1, keepdim=True) # (b..., neig, 1)
        # hash neighbors' id and look up table
        hash_ids = fast_hash(inds, self.primes, self.hashmap_size) # (b..., neig)
        neig_data = self.embedding(hash_ids) # (b..., neig, feat)
        return torch.sum(neig_data * w, dim=-2) # (b..., feat)


class SineLayer(nn.Module):
    # See paper sec. 3.2, final paragraph, and supplement Sec. 1.5 for discussion of omega_0.
    
    # If is_first=True, omega_0 is a frequency factor which simply multiplies the activations before the 
    # nonlinearity. Different signals may require different omega_0 in the first layer - this is a 
    # hyperparameter.
    
    # If is_first=False, then the weights will be divided by omega_0 so as to keep the magnitude of 
    # activations constant, but boost gradients to the weight matrix (see supplement Sec. 1.5)
    
    def __init__(self, in_features, out_features, bias=True,
                 is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        
        self.init_weights()
    
    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 
                                             1 / self.in_features)      
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0, 
                                             np.sqrt(6 / self.in_features) / self.omega_0)
        
    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))
    
    def forward_with_intermediate(self, input): 
        # For visualization of activation distributions
        intermediate = self.omega_0 * self.linear(input)
        return torch.sin(intermediate), intermediate
    
    
class Siren(nn.Module):
    def __init__(self, in_dim, hidden_dims, out_dim, first_omega_0=30, hidden_omega_0=30.):
        super().__init__()
        
        self.net = []
        self.net.append(SineLayer(in_dim, hidden_dims[0], 
                                  is_first=True, omega_0=first_omega_0))

        for i in range(len(hidden_dims)-2):
            self.net.append(SineLayer(hidden_dims[i+1], hidden_dims[i+2], 
                                      is_first=False, omega_0=hidden_omega_0))

        final_linear = nn.Linear(hidden_dims[-1], out_dim*2)
        
        with torch.no_grad():
            final_linear.weight.uniform_(-np.sqrt(6 / hidden_dims[-1]) / hidden_omega_0, 
                                            np.sqrt(6 / hidden_dims[-1]) / hidden_omega_0)
            
        self.net.append(final_linear)
        
        self.net = nn.Sequential(*self.net)
    
    def forward(self, coords):
        coords = coords.clone().detach().requires_grad_(True) # allows to take derivative w.r.t. input
        output = self.net(coords)
        return torch.view_as_complex(output.reshape(output.shape[:-1] + (-1, 2)))
    

class MLP(nn.Module):
    def __init__(
        self,
        in_dim, hidden_dims, out_dim):
        super().__init__()
        layers = []
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, out_dim*2))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.tensor):
        x = self.model(x)
        return torch.view_as_complex(x.reshape(x.shape[:-1] + (-1, 2)))

class ComplexGaborLayer2D(nn.Module):
    '''
        Implicit representation with complex Gabor nonlinearity with 2D activation function
        
        Inputs;
            in_features: Input features
            out_features; Output features
            bias: if True, enable bias for the linear operation
            is_first: Legacy SIREN parameter
            omega_0: Legacy SIREN parameter
            omega0: Frequency of Gabor sinusoid term
            sigma0: Scaling of Gabor Gaussian term
            trainable: If True, omega and sigma are trainable parameters
    '''
    
    def __init__(self, in_features, out_features, bias=True,
                 is_first=False, omega0=10.0, sigma0=10.0,
                 trainable=False):
        super().__init__()
        self.omega_0 = omega0
        self.scale_0 = sigma0
        self.is_first = is_first
        
        self.in_features = in_features
        
        if self.is_first:
            dtype = torch.float
        else:
            dtype = torch.cfloat
            
        self.freqs = nn.Linear(in_features, out_features, bias=bias)
        self.scale = nn.Linear(in_features, out_features, bias=bias)
        
        if is_first:
            self.scale.weight.data.uniform_(-1 / in_features, 1 / in_features)
            self.freqs.weight.data.uniform_(-1 / in_features, 1 / in_features)
        else:
            self.freqs.weight.data.uniform_(-np.sqrt(6 / in_features) / omega0, 
                                             np.sqrt(6 / in_features) / omega0)
            self.scale.weight.data.uniform_(-np.sqrt(6 / in_features) / sigma0,
                                            np.sqrt(6 / in_features) / sigma0)
            
    
    def forward(self, input):
        omega = self.omega_0 * self.freqs(input)
        scale = self.scale_0 * self.scale(input)
        return torch.exp(-(scale * scale)) * torch.cos(omega)
    
class WIRE(nn.Module):
    def __init__(self, in_dim, hidden_dims,
                 out_dim,
                #  first_omega_0=10, hidden_omega_0=10., scale=10.0,
                 first_omega_0=10, hidden_omega_0=20., scale=10.0,
                 ):
        super().__init__()
        
        # All results in the paper were with the default complex 'gabor' nonlinearity
        self.nonlin = ComplexGaborLayer2D
        
        # Since complex numbers are two real numbers, reduce the number of 
        # hidden parameters by 4
        hidden_layers = len(hidden_dims)
        dtype = torch.cfloat
        self.complex = True
        self.wavelet = 'gabor'    
        
        # Legacy parameter
        self.pos_encode = False
            
        layers = []
        omega_0 = first_omega_0
        is_first = True
        for hidden_dim in hidden_dims:
            hidden_dim = hidden_dim
            layers.append(self.nonlin(in_dim,
                                      hidden_dim, 
                                      omega0=omega_0,
                                      sigma0=scale,
                                      is_first=is_first,
                                      trainable=False))
            in_dim = hidden_dim
            omega_0 = hidden_omega_0
            is_first = False
        layers.append(nn.Linear(in_dim, out_dim*2))
        self.model = nn.Sequential(*layers)
    
    def forward(self, coords):
        output = self.model(coords)

        return torch.view_as_complex(output.reshape(output.shape[:-1] + (-1, 2)))


class BSpline(nn.Module):
    def __init__(self, degree, n_knots, n_components=1, x_min=0, x_max=2 * np.pi, complex_coeffs=False):
        super(BSpline, self).__init__()
        self.degree = degree
        self.complex_coeffs = complex_coeffs
        self.n_components = n_components
        
        # Define knots and initialize coefficients as learnable parameters
        knots = np.linspace(x_min, x_max, n_knots)
        knots = np.concatenate(([x_min] * degree, knots, [x_max] * degree))
        self.register_buffer('knots', torch.tensor(knots, dtype=torch.float32))
        
        # Learnable coefficients for each component
        n_coeffs = len(self.knots) - degree - 1
        dtype = torch.cfloat if complex_coeffs else torch.float32
        # Initialize coefficients closer to a realistic range to avoid boundary issues
        self.coeffs = nn.Parameter(torch.randn(n_components, n_coeffs, dtype=dtype) * 0.1)  # (n_components, n_coeffs)

    def forward(self, x):
        x = (x + 1) / 2
        n_basis = len(self.knots) - self.degree - 1
        
        # Initialize the zeroth-degree basis functions
        dtype = torch.cfloat if self.complex_coeffs else torch.float32
        basis = torch.zeros((len(x), n_basis), device=x.device, dtype=dtype)  # (n_samples, n_basis)

        # Compute the zeroth-degree basis functions
        basis[:, :n_basis] = ((self.knots[:n_basis] <= x) & (x <= self.knots[1:n_basis+1])).float()  # Modified condition to include the last knot

        # Compute the higher-degree basis functions in a vectorized manner
        for k in range(1, self.degree + 1):
            # left = (x - self.knots[:n_basis-k]) / (self.knots[k:n_basis] - self.knots[:n_basis-k] + 1e-8)
            # right = (self.knots[k+1:n_basis+1] - x) / (self.knots[k+1:n_basis+1] - self.knots[1:n_basis-k+1] + 1e-8)
            # basis_left = left[:, :n_basis-k] * basis[:, :n_basis-k]
            # basis_right = right[:, :n_basis-k] * basis[:, 1:n_basis-k+1]
            # basis = torch.cat([basis_left + basis_right, basis[:, n_basis-k:]], dim=1)
            left_num = (x - self.knots[:n_basis-k])
            left_den = (self.knots[k:n_basis] - self.knots[:n_basis-k] + 1e-8)
            left = (left_num / left_den) * basis[:, :n_basis-k]
            
            right_num = (self.knots[k+1:n_basis+1] - x)
            right_den = (self.knots[k+1:n_basis+1] - self.knots[1:n_basis-k+1] + 1e-8)
            right = (right_num / right_den) * basis[:, 1:n_basis-k+1]
            
            basis[:, :n_basis-k] = left + right
        
        # Compute the final prediction for each component
        y_pred = torch.einsum('ij,kj->ik', basis, self.coeffs)  # (n_samples, n_components)

        # Ensure that the final basis functions cover the last interval correctly
        # y_pred = torch.where((x >= self.knots[self.degree]) & (x <= self.knots[-self.degree-1]), y_pred, torch.zeros_like(y_pred))

        return y_pred

class COtcnnMLP(nn.Module):
    def __init__(self, enc_dim, out_dim, model_config):
        super(COtcnnMLP, self).__init__()
        self.mlp = tcnn.Network(enc_dim, out_dim*2, model_config)

    def forward(self, x: torch.tensor):
        x = self.mlp(x).reshape(x.shape[:-1] + (-1, 2))
        return torch.view_as_complex(x)

class tcnnHashgridEncoder(nn.Module):
    def __init__(self, dim, encoding_config):
        super().__init__()
        self.pseudo_1d = False
        if dim == 1:
            self.pseudo_1d = True
            dim = 2
        self.encoder = tcnn.Encoding(dim, encoding_config, dtype=torch.float32)
        self.output_dim = self.encoder.n_output_dims
    
    def forward(self, x):
        if self.pseudo_1d:
            x = torch.cat([x, torch.zeros_like(x)], dim=-1) # (..., 1) -> (..., 2)
            x = (x + 1) / 2  # change range from [-1, 1] to [0, 1] for t
            x = self.encoder(x)
        else:
            x_holder = torch.zeros(x.shape[:-1] + (self.output_dim,), device=x.device, dtype=x.dtype)
            dist_to_center = torch.sqrt(torch.sum(x**2, dim=-1, keepdim=False))  # (..., 1)
            x_roi = x[dist_to_center <= 1]  # (..., 2)
            x_roi = (x_roi + 1) / 2  # change range from [-1, 1] to [0, 1], sqrt because of the diagonal length during rotation
            x_holder[dist_to_center <= 1] = self.encoder(x_roi)
            # x = (x / np.sqrt(2) + 1) / 2    # change range from [-1, 1] to [0, 1], sqrt because of the diagonal length during rotation
            x_holder[dist_to_center > 1] = 0  # mask out points outside the unit circle
            x = x_holder
        return x

def get_model(in_dim, out_dim, encoding, model_type, hidden_dims):
    if encoding == 'fourier':
        encoder = FourierEncoder(in_dim, hidden_dims[0])
    elif encoding == 'hashgrid':
        # encoder = HashgridEncoder(in_dim)
        if in_dim == 1:
            encoding_config = {
                # "otype": "HashGrid",
                "otype": "Grid",
                "type": "Hash",
                "n_levels": 16,
                "n_features_per_level": 2,
                "log2_hashmap_size": 20,
                "base_resolution": 16,
                "per_level_scale": 1.3, #1.32, #1.26 #1.5  16*1.26^15 ~= 512
                "interpolation": "linear"
            }
        elif in_dim == 2:
            encoding_config = {
                # "otype": "HashGrid",
                "otype": "Grid",
                "type": "Hash",
                "n_levels": 16,
                "n_features_per_level": 2,
                "log2_hashmap_size": 20,
                "base_resolution": 16,
                "per_level_scale": 1.26, #1.26, #1.22, #1.32, #1.26 #1.5  16*1.26^15 ~= 512
                "interpolation": "linear"
            }
        encoder = tcnnHashgridEncoder(in_dim, encoding_config)
        # encoder = tcnn.Encoding(in_dim, encoding_config, dtype=torch.float32)
        # encoder.output_dim = encoder.n_output_dims
    elif encoding == 'none':
        encoder = NoneEncoder(in_dim)
    else:
        raise ValueError(f"Encoding type {encoding} is not supported.")
    enc_dim = encoder.output_dim

    if model_type == 'siren':
        model = Siren(enc_dim, hidden_dims, out_dim)
    elif model_type == 'mlp':
        model = MLP(enc_dim, hidden_dims, out_dim)
        # model_config = {
        #     "otype": "FullyFusedMLP",
        #     "activation": "ReLU",
        #     "output_activation": "None",
        #     "n_neurons": 64,
        #     "n_hidden_layers": 2
        # }
        # model = COtcnnMLP(enc_dim, out_dim, model_config)
    elif model_type == 'wire':
        model = WIRE(enc_dim, hidden_dims, out_dim)

    elif model_type == 'bspline':
        model = BSpline(degree=3, n_knots=30, x_min=0, x_max=1, n_components=out_dim, complex_coeffs=True)
    else:
        raise ValueError(f"MLP type {model_type} is not supported.")
    
    return nn.Sequential(encoder, model)


class SubspaceINRReconstructor():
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
        exp_id = f"{subject_name}_down{cfg.lowres_bases.recon_method}_{cfg.lowres_bases.downsample}_ncomp{cfg.network.n_components}_{cfg.comments}"
        with open_dict(cfg):
            cfg.exp_id = exp_id
        wandb.init(project=cfg.wandb.project, name=exp_id, entity=cfg.wandb.entity, config=dict(cfg))

        # prepare data
        # first we prepare the unbinned high resolution data, with csm rotation
        rotated_grid, kdata, ktraj, csm, csm_interpolated, t_spokes, grid = self._prepare_data(kdata, ktraj, csm)
        self.rotated_grid = rotated_grid    # (nSpokes, nFE, nFE, 2)
        self.kdata = kdata  # (nSpokes, nc, nFE)
        self.ktraj = ktraj
        self.csm = csm  # (nc, nFE, nFE)
        self.csm_interpolated = csm_interpolated  # (nSpokes, nc, nFE, nFE)
        self.t_spokes = t_spokes
        self.grid = grid

        # prepare spatial model
        self.model_spatial = self._build_model(cfg.network.spatial)
        self.loss_spatial = self._get_loss(cfg.training.pretrain.spatial.loss)
        self.regularizer_spatial = self._get_regularizer(cfg.training.pretrain.spatial.regularizer)
        self.optimizer_spatial = self._get_optimizer(
            cfg.training.pretrain.spatial.optimizer.type, self.model_spatial, 
            lr=cfg.training.pretrain.spatial.optimizer.lr)

        # prepare temporal model
        self.model_temporal = self._build_model(cfg.network.temporal)
        self.loss_temporal = self._get_loss(cfg.training.pretrain.temporal.loss)
        self.regularizer_temporal = self._get_regularizer(cfg.training.pretrain.temporal.regularizer)
        self.optimizer_temporal = self._get_optimizer(
            cfg.training.pretrain.temporal.optimizer.type, self.model_temporal, 
            lr=cfg.training.pretrain.temporal.optimizer.lr)

        # different lr for spatial and temporal
        self.loss_joint = self._get_loss(cfg.training.jointtrain.loss)
        self. optimizer_joint = self._get_optimizer(
            cfg.training.jointtrain.optimizer.type, [self.model_spatial, self.model_temporal], 
            [cfg.training.jointtrain.optimizer.spatial_lr, cfg.training.jointtrain.optimizer.temporal_lr])
        
        # prepare low resolution bases when enabled
        if cfg.lowres_bases.enabled:
            # prepare binned data for pre-reconstruction with iterative methods
            kdata_binned_lr, kpos_binned_lr, csm_lr, t_binned = self._prepare_binned_data(
                kdata, ktraj, csm, t_spokes, downsample=cfg.lowres_bases.downsample, 
                bin_size=cfg.lowres_bases.bin_size, overlap=cfg.lowres_bases.overlap)

            # define t_bined
            self.t_binned = t_binned[:, None]   # (nbins, 1)

            # reconstruct low resolution images
            recon_lr = self._recon_lr(kdata_binned_lr, kpos_binned_lr, csm_lr, cfg.lowres_bases.recon_iter, cfg.lowres_bases.lambda_tv)

            # log the low resolution images
            wandb.log({'recon_lr': ndarray2video(recon_lr, range=cfg.validation.disp_range, fps=10, format='gif')}, step=0)
            
            # extract lr temporal bases and spatial bases
            _, _, self.S = self._fit_bases(recon_lr, t_binned, cfg.training.pretrain)

    def _build_model(self, cfg):
        r"""
        Build the model for the reconstruction.
        Args:
            cfg (OmegaConf): model configuration, must have in_dim, n_components, encoding, model_type, hidden_dims.
        Returns:
            nn.Module: model object
        """
        return get_model(cfg.in_dim, cfg.n_components, cfg.encoding, cfg.model_type, cfg.hidden_dims).to(self.device)
    
    def _get_loss(self, loss_cfg):
        r"""
        Get loss function for the model.
        Args:
            loss_cfg (OmegaConf): loss configuration, must have name.
        Returns:
            Loss: loss object.
        """
        if loss_cfg.type == 'mse':
            return CMSELoss()
        elif loss_cfg.type == 'l1':
            return CL1Loss()
        elif loss_cfg.type == 'weighted_k_mse':
            return WeightedKSpaceMSELoss(loss_cfg.nFE)
        elif loss_cfg.type == 'sinogram_mse':
            return SinogramMSELoss()
        else:
            raise ValueError(f"Loss {loss_cfg.type} is not supported.")
        
    def _get_regularizer(self, reg_cfg):
        r"""
        Get regularizer for the model.
        Args:
            reg_cfg (OmegaConf): regularizer configuration, must have type and weight.
        Returns:
            Regularizer: regularizer object.
        """
        if reg_cfg.type == 'none':
            return NoneRegularizer()
        elif reg_cfg.type == 'tv_bases':
            return TVBasesRegularizer(reg_cfg.weight)
        else:
            raise ValueError(f"Regularizer {reg_cfg.type} is not supported.")
        
    def _get_optimizer(self, opt_type, model, lr):
        r"""
        Get optimizer for the model.
        Args:
            type (str): optimizer type.
            model (nn.Module or list of nn.Module): model to optimize.
            lr (float or list of float): learning rate.
        Returns:
            torch.optim.Optimizer: optimizer.
        """
        if type(lr) == list:
            assert len(lr) == len(model) # different lr for spatial and temporal
            params = [{'params': m.parameters(), 'lr': lr} for m, lr in zip(model, lr)]
        elif type(model) == List:
            params = [{'params': m.parameters(), 'lr': lr} for m in model]
        else:
            params = [{'params': model.parameters(), 'lr': lr}]

        if opt_type == 'adam':
            return torch.optim.Adam(params, weight_decay=1e-5)
        elif opt_type == 'adamw':
            return torch.optim.AdamW(params, weight_decay=1e-5)
        elif opt_type == 'sgd':
            return torch.optim.SGD(params, momentum=0.9, weight_decay=1e-5)
        elif opt_type == 'adamax':
            return torch.optim.Adamax(params, weight_decay=1e-5)
        else:
            raise ValueError(f"Optimizer {opt_type} is not supported.")


    def _prepare_data(self, kdata, ktraj, csm):
        r"""
        Prepare the data for the reconstruction.
        Args:
            kdata (np.ndarray): k-space data, (nspokes, nc, nFE) or (nt, nspokes, nc, nFE), np.complex64.
            ktraj (np.ndarray): k-space trajectory, (nspokes, nFE, 2) or (nt, nspokes, nFE, 2), np.float32.
            csm (np.ndarray): coil sensitivity maps, (nc, nFE, nFE), np.complex64.
        Returns:
            rotated_grid (torch.tensor): rotated grid for each spoke, (nSpokes, nFE, nFE, 2), torch.float32.
            kdata (torch.tensor): k-space data, (nSpokes, nc, nFE), torch.complex64.
            ktraj (torch.tensor): k-space trajectory, (nSpokes, nFE, 2), torch.float32.
            csm (torch.tensor): coil sensitivity maps, (nc, nFE, nFE), torch.complex64.
            csm_interpolated (torch.tensor): interpolated coil sensitivity maps, (nSpokes, nc, nFE, nFE), torch.complex64.
            t_spokes (torch.tensor): time for each spoke, (nSpokes,), torch.float32.
            grid (torch.tensor): grid for each spoke, (nFE, nFE, 2), torch.float32.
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
        # generate grid
        x = np.linspace(-1, 1, nFE+1)[:-1]
        y = np.linspace(-1, 1, nFE+1)[:-1]
        grid = np.stack(np.meshgrid(x, y, indexing='ij'), axis=-1)  # (nFE, nFE, 2)
        if not bin_flag:
            # unbinned data
            t_spokes = np.linspace(-1, 1, nspokes+1)[:-1]    # (nSpokes,)
        elif bin_flag:
            # binned data
            t_phases = np.linspace(-1, 1, nt+1)[:-1]    # (nt,)
            t_spokes = np.repeat(t_phases, nspokes_phase)    # (nspokes,)

        # calculate the rotation angle for each spoke
        theta = np.arctan2(ktraj[:,0,1], ktraj[:,0,0])     # (nSpokes,) 
        theta += np.pi/2    # rotate the grid by 90 degrees to get the vertical direction

        # generate rotation matrix for each spoke
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        RotMat = np.zeros((len(theta), 2, 2))
        RotMat[:, 0, 0] = cos_theta
        RotMat[:, 0, 1] = -sin_theta
        RotMat[:, 1, 0] = sin_theta
        RotMat[:, 1, 1] = cos_theta

        # generate rotated meshgrid for each spoke
        flatten_grid = np.reshape(grid, (nFE*nFE, 2))    # (nFE*nFE, 2)
        rotated_grid = np.einsum('ijk,lk->ilj', RotMat, flatten_grid)   # (nSpokes, nFE*nFE, 2)
        rotated_grid = np.reshape(rotated_grid, (nspokes, nFE, nFE, 2))      # (nSpokes, nFE, nFE, 2)

        # interpolate the coil sensitivity maps to the rotated grid
        rotated_grid = torch.tensor(rotated_grid, device=self.device, dtype=torch.float32)  # (nSpokes, nFE, nFE, 2)
        csm = torch.tensor(csm, device=self.device, dtype=torch.complex64)  # (nc, nFE, nFE)

        csm_real = csm.real[None].expand((nspokes, -1, -1, -1))     # (nSpokes, nc, nFE, nFE)
        csm_imag = csm.imag[None].expand((nspokes, -1, -1, -1))     # (nSpokes, nc, nFE, nFE)

        csm_real_interpolated = torch.zeros((nspokes, nc, nFE, nFE), device=self.device, dtype=torch.float32)
        csm_imag_interpolated = torch.zeros((nspokes, nc, nFE, nFE), device=self.device, dtype=torch.float32)

        rotated_grid_interp = rotated_grid[..., [1, 0]]    # (nSpokes, nFE, nFE, 2)

        csm_real_interpolated = F.grid_sample(csm_real, rotated_grid_interp, mode='bilinear', align_corners=True)
        csm_imag_interpolated = F.grid_sample(csm_imag, rotated_grid_interp, mode='bilinear', align_corners=True)
        csm_interpolated = torch.complex(csm_real_interpolated, csm_imag_interpolated)  # (nSpokes, nc, nFE, nFE)

        # to cpu tensor
        rotated_grid = rotated_grid.clone().cpu().detach() # (nSpokes, nFE, nFE, 2)
        kdata = torch.tensor(kdata, device='cpu', dtype=torch.complex64) # (nSpokes, nc, nFE)
        ktraj = torch.tensor(ktraj, device='cpu', dtype=torch.float32) # (nSpokes, nFE, 2)
        csm = csm.clone().cpu().detach()   # (nc, nFE, nFE)
        csm_interpolated = csm_interpolated.clone().cpu().detach() # (nSpokes, nc, nFE, nFE)
        t_spokes = torch.tensor(t_spokes, device='cpu', dtype=torch.float32)   # (nSpokes,), range [-1, 1]
        grid = torch.tensor(grid, device='cpu', dtype=torch.float32)   # (nFE, nFE, 2)

        return rotated_grid, kdata, ktraj, csm, csm_interpolated, t_spokes, grid
        

    def _prepare_binned_data(self, kdata, ktraj, csm, t_spokes, downsample, bin_size, overlap):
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
        nFE_lr = int(nFE / downsample)
        nspokes = kdata.shape[0]

        # keep the center part of the k-space
        start_idx = int(nFE/2 - nFE_lr/2)
        end_idx = int(nFE/2 + nFE_lr/2)
        kdata_lr = kdata[..., start_idx:end_idx]     # (nspokes, nc, nFE_lr)
        ktraj_lr = ktraj[..., start_idx:end_idx, :]  # (nspokes, nFE_lr, 2)

        # rescale the k-space trajectory to [-pi, pi] for nufft calculation
        ktraj_lr *= (nFE/nFE_lr)

        # generate low resolution csm
        kcsm = fft2c_torch(csm, dim=(-2,-1))  # (nc, nFE, nFE)
        kcsm_lr = kcsm[..., start_idx:end_idx, start_idx:end_idx]    # (nc, nFE_lr, nFE_lr)
        csm_lr = ifft2c_torch(kcsm_lr, dim=(-2,-1))    # (nc, nFE_lr, nFE_lr)
        # TODO: image domain downsampling for csm to avoid singular points

        # bin the spokes
        indent = bin_size - overlap
        nbins = int(np.floor((nspokes - overlap) / indent))

        kdata_binned_lr = torch.zeros((nbins, nc, bin_size, nFE_lr), device=self.device, dtype=torch.complex64) # (nbins, nc, bin_size, nFE_lr)
        kpos_binned_lr = torch.zeros((nbins, 2, bin_size, nFE_lr), device=self.device, dtype=torch.float32) # (nbins, 2, bin_size, nFE_lr)
        t_binned = torch.zeros(nbins, device=self.device, dtype=torch.float32)  # (nbins,)
        for i in range(nbins):
            start = i * indent
            end = start + bin_size
            kdata_binned_lr[i] = kdata_lr[start:end].permute(1, 0, 2)   # (nc, nspokes, nFE_lr)
            kpos_binned_lr[i] = ktraj_lr[start:end].permute(2, 0, 1)    # (2, nspokes, nFE_lr)
            t_binned[i] = (t_spokes[start] + t_spokes[end-1]) / 2       # the center of bin

        return kdata_binned_lr, kpos_binned_lr, csm_lr, t_binned

    def _recon_lr(self, kdata_binned_lr, kpos_binned_lr, csm_lr, niter, lambda_tv=0.02):
        r"""
        Reconstruct low resolution images from binned data with GRASP (with BART)
        Args:
            kdata_binned_lr: (nbins, nc, bin_size, nFE_lr)
            kpos_binned_lr: (nbins, 2, bin_size, nFE_lr), range [-pi, pi]
            csm_lr: (nc, nFE_lr, nFE_lr)
        Returns:
            recon_lr: reconstructed low resolution images, (nphases, nx, ny)
        """
        # prepare the data for bart
        # bart expects
        # kdata: (1, nFE, nspokes_per_frame, nc, 1, 1, 1, 1, 1, 1, nphases)
        # traj: (3, nFE, nspokes_per_frame, 1, 1, 1, 1, 1, 1, 1, nphases), 3 for x, y, z, scaled to -nFE/osf, nFE/osf
        # sens: (nx, ny, 1, nc)

        nbins, nc, bin_size, nFE_lr = kdata_binned_lr.shape

        ksp = kdata_binned_lr.permute(3, 2, 1, 0)   # (nFE_lr, bin_size, nc, nbins)
        ksp = ksp[None,:,:,:,None,None,None,None,None,None,:]  # (1, nFE_lr, bin_size, nc, 1, 1, 1, 1, 1, 1, nbins)
        ksp = ksp.detach().cpu().numpy()

        traj = kpos_binned_lr * (nFE_lr / torch.pi / 2)     # kpos range [-nFE//2, nFE//2] for bart reconstruction
        traj = traj.permute(1, 3, 2, 0)   # (2, nFE_lr, bin_size, nbins)
        traj = torch.cat([traj, torch.zeros_like(traj[0:1])], dim=0)  # (3, nFE_lr, bin_size, nbins)
        traj = traj[:,:,:,None,None,None,None,None,None,None,:] # (3, nFE_lr, bin_size, 1, 1, 1, 1, 1, 1, 1, nbins)
        traj = traj.detach().cpu().numpy()

        sens = csm_lr.permute(1, 2, 0)    # (nFE_lr, nFE_lr, nc)
        sens = sens[:,:,None,:]  # (nFE_lr, nFE_lr, 1, nc)
        sens = sens.detach().cpu().numpy()

        # bart grasp reconstruction
        # -S rescale the output
        # -u50. rho for ADMM
        # -i30 number of iterations
        # -RT:1024:0:0.02 Total Variation regularization, 1024 for bitmask of temporal dimension, 0 for transform flag, 0.02 for regularization parameter
        # recon_lr = bart(1, f"pics -S -u50. -i30 -RT:{1024}:0:0.02 -t", traj, ksp, sens)  # (nx, ny, 1,1,1,1,1,1,1,1, nphases)
        # recon_lr = bart(1, f"pics -S -u50. -i80 -RT:{1024}:0:0.002 -t", traj, ksp, sens)  # (nx, ny, 1,1,1,1,1,1,1,1, nphases)
        recon_lr = bart(1, f"pics -S -u50. -i{niter} -RT:{1024}:0:{lambda_tv} -t", traj, ksp, sens)  # (nx, ny, 1,1,1,1,1,1,1,1, nphases)
        recon_lr = np.squeeze(recon_lr)  # (nx, ny, nphases)
        recon_lr = torch.tensor(recon_lr, device=self.device, dtype=torch.complex64)  # (nx, ny, nphases)
        recon_lr = recon_lr.permute(2, 0, 1)     # (nphases, nx, ny)

        # recon_lr = mvs.center_crop(recon_lr, (160, 160))  # (nphases, 160, 160)

        return recon_lr

    def _fit_bases(self, recon_lr, t_binned, pretrain_cfg):
        r"""
        Fit the temporal and spatial bases for the low resolution images.
        Args:
            recon_lr (torch.tensor): low resolution images, (nphases, nx, ny), np.complex64.
            t_binned (torch.tensor): time stamps for each bin, (nbins,), np.float32.
            pretrain_cfg (OmegaConf): pretraining configuration.
        Returns:
            temporal_bases (torch.tensor): temporal bases, (nt, n_components), np.complex64.
            spatial_bases (torch.tensor): spatial bases, (nx, ny, n_components), np.complex64.
            S (torch.tensor): singular values of the casorati matrix, (n_components,), np.float32.
        """
        n_comp = pretrain_cfg.spatial.n_components
        nt, nx, ny = recon_lr.shape
        casorati = recon_lr.reshape(nt, nx * ny).T  # Reshape to (nx*ny, nt)
        U, S, Vh = torch.linalg.svd(casorati, full_matrices=False)
        Vh = Vh.resolve_conj()
        spatial_bases = U[:, :n_comp].reshape(nx, ny, n_comp) * torch.sqrt(S)[None, None][:,:,:n_comp]  # (nx, ny, n_comp)
        temporal_bases = Vh[:n_comp, :].T * torch.sqrt(S)[None][:, :n_comp]  # (nt, n_comp)

        # fitting temporal bases
        if pretrain_cfg.temporal.enabled:
            n_iter = pretrain_cfg.temporal.n_iter
            # duplicate the first and last point for -1 and 1
            # TODO: better way to handle the boundary? reflect the temporal bases?
            t_binned = torch.cat([torch.tensor([-1], device=t_binned.device), 
                                  t_binned, torch.tensor([1], device=t_binned.device)]).detach().clone()
            temporal_bases = torch.cat([temporal_bases[1:2,:], temporal_bases, 
                                        temporal_bases[-2:-1,:]], dim=0).detach().clone()

            # interpolate the temporal bases to higher resolution
            t_binned = F.interpolate(t_binned[None,None], scale_factor=pretrain_cfg.temporal.upscale,
                                      mode='linear', align_corners=True)[0,0]  # (nt, 1), range [center of 1st bin, center of last bin]
            # interpolate temporal bases only along the nt dimension
            temporal_bases_real = temporal_bases.real
            temporal_bases_imag = temporal_bases.imag
            temporal_bases_real_interp = F.interpolate(temporal_bases_real.permute(1, 0).unsqueeze(0), 
                                                       scale_factor=pretrain_cfg.temporal.upscale, mode='linear', 
                                                       align_corners=True).squeeze(0).permute(1, 0)  # (nt, n_comp)
            temporal_bases_imag_interp = F.interpolate(temporal_bases_imag.permute(1, 0).unsqueeze(0), 
                                                       scale_factor=pretrain_cfg.temporal.upscale, mode='linear', 
                                                       align_corners=True).squeeze(0).permute(1, 0)  # (nt, n_comp)
            temporal_bases = torch.complex(temporal_bases_real_interp, temporal_bases_imag_interp)  # (nt, n_comp)

            t = t_binned[:,None]    # (nt, 1)
            for i in range(n_iter):
                self.optimizer_temporal.zero_grad()
                pred = self.model_temporal(t)   # (nt, n_comp)
                loss_dc = self.loss_temporal(pred, temporal_bases)
                reg = self.regularizer_temporal(pred[None])
                loss = loss_dc + reg
                loss.backward()
                self.optimizer_temporal.step()
                if i % 100 == 0:
                    print(f"Temporal bases fitting iteration {i}, loss: {loss.item()}, dc: {loss_dc.item()}, reg: {reg.item()}")
            print(f"Temporal bases fitting done with {n_iter} iterations")

        # fitting spatial bases
        if pretrain_cfg.spatial.enabled:
            # interpolate the spatial bases to higher resolution
            scale = pretrain_cfg.spatial.upscale
            n_iter = pretrain_cfg.spatial.n_iter
            real_part = spatial_bases.real
            imag_part = spatial_bases.imag
            real_interp = F.interpolate(real_part.permute(2, 0, 1).unsqueeze(0), size=[int(nx*scale), int(ny*scale)], mode='bilinear', align_corners=True)
            imag_interp = F.interpolate(imag_part.permute(2, 0, 1).unsqueeze(0), size=[int(nx*scale), int(ny*scale)], mode='bilinear', align_corners=True)
            spatial_bases_interp = torch.complex(real_interp.squeeze(0), imag_interp.squeeze(0)).permute(1, 2, 0)  # (nx*scale, ny*scale, n_comp)
            grid = torch.stack(torch.meshgrid(
                    torch.linspace(-1, 1, int(nx*scale)+1, device=t_binned.device)[:-1], 
                    torch.linspace(-1, 1, int(ny*scale)+1, device=t_binned.device)[:-1], indexing='ij'), dim=-1)  # (nx, ny, 2)

            for i in range(n_iter):
                self.optimizer_spatial.zero_grad()
                grid_batch_size = grid.shape[:-1]
                pred = self.model_spatial(grid.reshape(-1, 2))  # (nx*ny, n_comp)
                pred = pred.reshape(grid_batch_size + (n_comp,))  # (nx, ny, n_comp)
                loss_dc = self.loss_spatial(pred, spatial_bases_interp)
                reg = self.regularizer_spatial(pred[None])
                loss = loss_dc + reg
                loss.backward()
                self.optimizer_spatial.step()
                if i % 100 == 0:
                    print(f"Spatial bases fitting iteration {i}, loss: {loss.item()}, dc: {loss_dc.item()}, reg: {reg.item()}")
            print(f"Spatial bases fitting done with {n_iter} iterations")

        # visualize the bases in wandb
        fig_temporal, fig_spatial = self.vis_bases(spatial_bases, temporal_bases, t_binned)
        plt.close()

        return spatial_bases, temporal_bases, S[:n_comp]

    def vis_bases(self, spatial_bases_lr, temporal_bases_lr, t_bin):
        r"""
        Visualize the learned bases.
        Args:
            spatial_bases_lr (torch.tensor): low resolution spatial bases, (nx, ny, n_comp), np.complex64.
            temporal_bases_lr (torch.tensor): low resolution temporal bases, (nt, n_comp), np.complex64.
            t_bin (torch.tensor): time stamps for each bin, (nbins,), np.float32.
        Returns:
            fig_temporal (matplotlib.figure.Figure): figure for temporal bases.
            fig_spatial (matplotlib.figure.Figure): figure for spatial bases.
        """
        t_dense = torch.linspace(-1, 1, 1000+1, device=self.device)[:-1,None]   # (nt, 1)
        grid_dense = torch.stack(torch.meshgrid(
            torch.linspace(-1, 1, 256+1, device=self.device)[:-1],
            torch.linspace(-1, 1, 256+1, device=self.device)[:-1], indexing='ij'), dim=-1)  # (nx, ny, 2)
        with torch.no_grad():
            temporal_bases = self.model_temporal(t_dense)  # (nt, n_comp)
            grid_batch_size = grid_dense.shape[:-1]
            spatial_bases = self.model_spatial(grid_dense.reshape(-1, 2))  # (nx, ny, n_comp)
            spatial_bases = spatial_bases.reshape(grid_batch_size + (spatial_bases.shape[-1],))  # (nx, ny, n_comp)

        temporal_bases = temporal_bases.abs().T.cpu().detach().numpy()  # (n_comp, nt)
        spatial_bases = spatial_bases.abs().permute(2,0,1).cpu().detach().numpy()  # (n_comp, nx, ny)
        temporal_bases_lr = temporal_bases_lr.abs().T.cpu().detach().numpy()  # (n_comp, nt)
        spatial_bases_lr = spatial_bases_lr.abs().permute(2,0,1).cpu().detach().numpy()  # (n_comp, nx, ny)
        t_bin = t_bin.cpu().detach().numpy()  # (nbins,)
        t_dense = t_dense.cpu().detach().numpy()  # (nt, 1)

        ncomp, nt = temporal_bases.shape
        nrow = 2
        ncol = int(np.ceil(ncomp / nrow))
        fig_temporal, ax = plt.subplots(nrow, ncol, figsize=(ncol*3, nrow*3))
        for i in range(ncomp):
            ax[i//ncol, i%ncol].plot(t_bin, temporal_bases_lr[i], 'o', label='decomposed')
            ax[i//ncol, i%ncol].plot(t_dense, temporal_bases[i], label='learned')
            ax[i//ncol, i%ncol].set_title(f"Temporal basis {i}")
            ax[i//ncol, i%ncol].legend()
        plt.tight_layout()

        ncomp, nx, ny = spatial_bases.shape
        nrow = 2
        ncol = ncomp
        fig_spatial, ax = plt.subplots(nrow, ncol, figsize=(ncol*3, nrow*3))
        for i in range(ncomp):
            ax[0, i].imshow(spatial_bases_lr[i], cmap='gray')
            ax[0, i].set_title(f"Low resolution spatial basis {i}")
            ax[0, i].axis('off')
            ax[1, i].imshow(spatial_bases[i], cmap='gray')
            ax[1, i].set_title(f"Learned spatial basis {i}")
            ax[1, i].axis('off')
        plt.tight_layout()

        wandb.log({
            'spatial_bases_fit': wandb.Image(fig_spatial),
            'temporal_basesfit': wandb.Image(fig_temporal)
        })
        return fig_temporal, fig_spatial

    def _get_img(self, grid, t):
        r"""
        Get the image from the bases.
        Args:
            grid: (<nb,> nx, ny, 2)
            t: (<nb,> nt, 1)
        Returns:
            img: (<nb,> nt, nx, ny)
            spatial_bases: (<nb,> nx, ny, n_comp)
            temporal_bases: (<nb,> nt, n_comp)
        """
        grid_batch_size = grid.shape[:-1]
        spatial_bases = self.model_spatial(grid.reshape(-1, 2))    # (<nb,> nx, ny, n_comp)
        spatial_bases = spatial_bases.reshape(grid_batch_size + (spatial_bases.shape[-1],))  # (<nb,> nx, ny, n_comp)
        temporal_bases = self.model_temporal(t)     # (<nb,> nt, n_comp)
        img = torch.einsum('...ijk,...k->...ij', spatial_bases, temporal_bases)   # (<nb,> nt, nx, ny)
        return img, spatial_bases, temporal_bases
    
    def _log(self, epoch, loss, img, spatial_bases, temporal_bases, img_range=[0,0.6]):
        r"""
        Log the results to wandb.
        Args:
            epoch (int): current epoch.
            loss (float): current loss.
            img (torch.tensor): reconstructed images, (nt, nx, ny), np.float32.
            spatial_bases (torch.tensor): spatial bases, (nx, ny, n_comp), np.complex64.
            temporal_bases (torch.tensor): temporal bases, (nt, n_comp), np.complex64.
            img_range (list): range for the image.
        """
        # prepare teh image
        img = img.squeeze().abs().cpu().detach().numpy()  # (nt, nx, ny)
        img_video = ndarray2video(img, range=img_range, fps=10, format='gif')

        # prepare the spatial bases
        spatial_bases = spatial_bases.squeeze().permute(2,0,1).cpu().detach().numpy() # (n_comp, nx, ny)
        ncomp = spatial_bases.shape[0]
        nrow = 2
        ncol = int(np.ceil(ncomp / nrow))
        spatial_bases = mvs.plot_array(np.abs(spatial_bases), M=nrow, N=ncol)
        spatial_bases /= np.max(spatial_bases)
        spatial_bases = (spatial_bases * 255).astype(np.uint8)

        # prepare the temporal bases
        temporal_bases = temporal_bases.squeeze().abs().T.cpu().detach().numpy()      # (n_comp, nt)
        fig, axis = plt.subplots(nrow, ncol, figsize=(ncol*3, nrow*3))
        for i in range(ncomp):
            ax = axis[i//ncol, i%ncol]
            ax.plot(temporal_bases[i])
            ax.set_xlim([0, temporal_bases.shape[1]])
            ax.set_ylim([0, temporal_bases.max()*1.2])
            ax.set_title(f"Temporal basis {i}")
        plt.tight_layout()

        # log to wandb
        wandb.log({
            'epoch': epoch,
            'loss': loss,
            'recon': img_video,
            'spatial_bases': wandb.Image(spatial_bases, mode='L'),
            'temporal_bases': wandb.Image(fig)
        })
        plt.close()
    
    def _save_model(self, epoch):
        r"""
        Save the model to the checkpoint.
        Args:
            epoch (int): current epoch.
        """
        model_file = os.path.join(self.checkpoint_dir, f"checkpoint_{epoch}.pt")
        print(f"Saving model to {model_file}")
        torch.save({
            'epoch': epoch,
            'model_spatial': self.model_spatial.state_dict(),
            'model_temporal': self.model_temporal.state_dict(),
            'optimizer_spatial': self.optimizer_spatial.state_dict(),
            'optimizer_temporal': self.optimizer_temporal.state_dict()
        }, model_file)
        print(f"Model saved successfully")

    def _load_model(self, model_file):
        r"""
        Load the model from the checkpoint.
        Args:
            model_file (str): model file.
        """
        print(f"Loading model from {model_file}")
        checkpoint = torch.load(model_file)
        self.model_spatial.load_state_dict(checkpoint['model_spatial'])
        self.model_temporal.load_state_dict(checkpoint['model_temporal'])
        self.optimizer_spatial.load_state_dict(checkpoint['optimizer_spatial'])
        self.optimizer_temporal.load_state_dict(checkpoint['optimizer_temporal'])
        print(f"Model loaded successfully")

    def _save_results(self, recon, spatial_bases=None, temporal_bases=None):
        r"""
        Save the results to the checkpoint.
        """
        pass


    def train(self, jointtrain_cfg, val_cfg):
        n_epochs = jointtrain_cfg.n_epochs
        n_epochs_freeze_temporal = jointtrain_cfg.n_epochs_freeze_temporal
        batch_size = jointtrain_cfg.batch_size
        val_im_size = val_cfg.im_size
        osf = val_cfg.osf
        val_interval = val_cfg.val_interval
        disp_range = val_cfg.disp_range

        nspokes, nc, nFE = self.kdata.shape
        n_iter_per_epoch = int(np.ceil(nspokes / batch_size))
        self.rotated_grid = self.rotated_grid.to(self.device)
        self.kdata = self.kdata.to(self.device)
        self.t_spokes = self.t_spokes.to(self.device)
        self.csm_interpolated = self.csm_interpolated.to(self.device)

        # disable joint training at the beginning
        if n_epochs_freeze_temporal > 0:
            self.optimizer = torch.optim.Adam([
                    {'params': self.model_spatial.parameters(), 'lr': jointtrain_cfg.spatial.lr},
                ], weight_decay=1e-5)
        
        for epoch in range(n_epochs):
            loss_epoch = 0
            dc_epoch = 0
            s_reg_epoch = 0
            t_reg_epoch = 0

            # enable joint training after n_epochs_freeze_spatial
            if epoch == n_epochs_freeze_temporal:
                self.optimizer = self.optimizer_joint   # enable joint training
            
            # training with all spokes
            for i in range(n_iter_per_epoch):
                self.loss_joint.zero_grad()
                start = i * batch_size//2
                end = min(start + batch_size, nspokes)
                
                rotated_grid = self.rotated_grid[start:end].detach().clone()    # (batch_size, nFE, nFE, 2)
                t_spokes = self.t_spokes[start:end, None].detach().clone()      # (batch_size, 1)
                kdata = self.kdata[start:end].detach().clone()
                csm = self.csm_interpolated[start:end].detach().clone()

                if end - start < batch_size:
                    # concatenate the last batch with the first batch to make a full batch
                    rotated_grid = torch.cat([rotated_grid, self.rotated_grid[:batch_size-(end-start)]], dim=0)
                    t_spokes = torch.cat([t_spokes, self.t_spokes[:batch_size-(end-start), None]], dim=0)
                    kdata = torch.cat([kdata, self.kdata[:batch_size-(end-start)]], dim=0)
                    csm = torch.cat([csm, self.csm_interpolated[:batch_size-(end-start)]], dim=0)

                img_pred, spatial_bases, temporal_bases = self._get_img(rotated_grid, t_spokes)

                loss_dc = self.loss_joint(img_pred, kdata, csm)
                reg_spatial = self.regularizer_spatial(spatial_bases)
                reg_temporal = self.regularizer_temporal(temporal_bases[None])
                loss = loss_dc + reg_spatial + reg_temporal

                loss.backward()
                self.optimizer.step()
                loss_epoch += loss.item()
                dc_epoch += loss_dc.item()
                s_reg_epoch += reg_spatial.item()
                t_reg_epoch += reg_temporal.item()

            loss_epoch /= n_iter_per_epoch
            dc_epoch /= n_iter_per_epoch
            s_reg_epoch /= n_iter_per_epoch
            t_reg_epoch /= n_iter_per_epoch

            print(f"Epoch {epoch}, loss: {loss_epoch}, dc: {dc_epoch}, s_reg: {s_reg_epoch}, t_reg: {t_reg_epoch}")

            if epoch % val_interval == 0:
                img, spatial_bases, temporal_bases = self.validate(val_im_size, osf=osf)
                self._log(epoch, loss_epoch, img, spatial_bases, temporal_bases, img_range=disp_range)
                
    def validate(self, im_size, t_bin=None, osf=1):
        if t_bin is not None:
            assert t_bin.shape[0] == im_size[0], "t_bin should have the same length as the temporal dimension of the image"
        with torch.no_grad():
            nt, nx, ny = im_size
            grid = torch.stack(torch.meshgrid(
                torch.linspace(-1, 1, nx+1, device=self.device)[:-1]/osf, 
                torch.linspace(-1, 1, ny+1, device=self.device)[:-1]/osf, indexing='ij'), dim=-1)  # (nx, ny, 2)
            if t_bin is not None:
                t = t_bin
            else:
                t = self.t_binned
            img, spatial_bases, temporal_bases = self._get_img(grid, t)
        return img, spatial_bases, temporal_bases
            


