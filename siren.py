import torch
import torch.nn as nn
import numpy as np
from typing import List, OrderedDict
from encoding import get_encoder
import encoding2
import math
# from nerfstudio.field_components import encodings as encoding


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
    def __init__(self, in_features, hidden_features, hidden_layers, out_features, outermost_linear=False, 
                 first_omega_0=30, hidden_omega_0=30.):
        super().__init__()
        
        self.net = []
        self.net.append(SineLayer(in_features, hidden_features, 
                                  is_first=True, omega_0=first_omega_0))
        self.net.append(nn.Dropout(0.1))

        for i in range(hidden_layers):
            self.net.append(SineLayer(hidden_features, hidden_features, 
                                      is_first=False, omega_0=hidden_omega_0))
            self.net.append(nn.Dropout(0.1))

        if outermost_linear:
            final_linear = nn.Linear(hidden_features, out_features)
            
            with torch.no_grad():
                final_linear.weight.uniform_(-np.sqrt(6 / hidden_features) / hidden_omega_0, 
                                              np.sqrt(6 / hidden_features) / hidden_omega_0)
                
            self.net.append(final_linear)
        else:
            self.net.append(SineLayer(hidden_features, out_features, 
                                      is_first=False, omega_0=hidden_omega_0))
        
        self.net = nn.Sequential(*self.net)
    
    def forward(self, coords):
        coords = coords.clone().detach().requires_grad_(True) # allows to take derivative w.r.t. input
        output = self.net(coords)
        return output

    def forward_with_activations(self, coords, retain_grad=False):
        '''Returns not only model output, but also intermediate activations.
        Only used for visualizing activations later!'''
        activations = OrderedDict()

        activation_count = 0
        x = coords.clone().detach().requires_grad_(True)
        activations['input'] = x
        for i, layer in enumerate(self.net):
            if isinstance(layer, SineLayer):
                x, intermed = layer.forward_with_intermediate(x)
                
                if retain_grad:
                    x.retain_grad()
                    intermed.retain_grad()
                    
                activations['_'.join((str(layer.__class__), "%d" % activation_count))] = intermed
                activation_count += 1
            else: 
                x = layer(x)
                
                if retain_grad:
                    x.retain_grad()
                    
            activations['_'.join((str(layer.__class__), "%d" % activation_count))] = x
            activation_count += 1

        return activations
    

class SirenModel(nn.Module):
    # SIREN network with fourier features
    def __init__(self, encoding_type, input_dim, hidden_features, hidden_layers, out_features, outermost_linear=False, 
                 first_omega_0=30, hidden_omega_0=30., B_sigma=10*np.pi):
        super().__init__()
        # random matrix for fourier features
        if encoding_type == 'lipmlp':
            if input_dim == 1:
                self.encoder = encoding2.MultiResHashGrid(input_dim, n_levels=16, n_features_per_level=8, log2_hashmap_size=17, base_resolution=32, finest_resolution=1024)
            else:
                self.encoder = encoding2.MultiResHashGrid(input_dim, n_levels=16, n_features_per_level=8, log2_hashmap_size=17, base_resolution=32, finest_resolution=512)
            self.siren = lipmlp([self.encoder.output_dim] + [hidden_features for i in range(hidden_layers)] + [out_features])
        elif encoding_type != 'hashgrid':
            self.encoder, out_encoder_dim = get_encoder(encoding_type, input_dim, multires=6, degree=4, num_levels=4, level_dim=2, base_resolution=4, desired_resolution=64)  # output_dim = num_levels*level_dim
            self.siren = Siren(out_encoder_dim, hidden_features, hidden_layers, out_features, outermost_linear, 
                           first_omega_0, hidden_omega_0)
        else:
            # self.encoder = encoding.HashEncoding(
            #         num_levels=8,
            #         min_res=2,
            #         max_res=128,
            #         log2_hashmap_size=13,
            #         features_per_level=2,
            #         hash_init_scale=0.001,
            #         implementation="tcnn",
            # )
            # out_encoder_dim = self.encoder.get_out_dim()
            if input_dim == 1:
                self.encoder = encoding2.MultiResHashGrid(input_dim, n_levels=16, n_features_per_level=8, log2_hashmap_size=17, base_resolution=32, finest_resolution=1024)
            else:
                self.encoder = encoding2.MultiResHashGrid(input_dim, n_levels=16, n_features_per_level=8, log2_hashmap_size=17, base_resolution=32, finest_resolution=512)
            out_encoder_dim = self.encoder.output_dim
            self.siren = MLP(out_encoder_dim, out_features, [hidden_features for i in range(hidden_layers)])

        # B = torch.randn((coord_dim, hidden_features//2), dtype=torch.float32) * B_sigma
        # self.register_buffer('B', B)
        # self.siren = Siren(out_encoder_dim, hidden_features, hidden_layers, out_features, outermost_linear, 
        #                    first_omega_0, hidden_omega_0)
        # self.siren = Siren(coord_dim, hidden_features, hidden_layers, out_features, outermost_linear, 
        #                    first_omega_0, hidden_omega_0)
    
    def forward(self, coords):
        # add fourier features
        coords = (coords / np.sqrt(2.) + 1) / 2. 
        features = self.encoder(coords)
        # features = torch.cat([torch.sin(coords @ self.B),
        #                       torch.cos(coords @ self.B)] , dim=-1) # (nspokes_keep, nFE, nFE, hidden_features)
        # features = coords
        return self.siren(features)
    

class SirenModel2(nn.Module):
    # SIREN network with fourier features
    def __init__(self, input_dim, hidden_features, hidden_layers, out_features, outermost_linear=False, 
                 first_omega_0=30, hidden_omega_0=30., B_sigma=10*np.pi):
        super().__init__()
        # random matrix for fourier features
        B = torch.randn((input_dim, hidden_features//2), dtype=torch.float32) * B_sigma
        self.register_buffer('B', B)
        self.siren = Siren(hidden_features, hidden_features, hidden_layers, out_features, outermost_linear, 
                           first_omega_0, hidden_omega_0)
        # self.siren = Siren(coord_dim, hidden_features, hidden_layers, out_features, outermost_linear, 
        #                    first_omega_0, hidden_omega_0)
    
    def forward(self, coords):
        # add fourier features
        features = torch.cat([torch.sin(coords @ self.B),
                              torch.cos(coords @ self.B)] , dim=-1) # (nspokes_keep, nFE, nFE, hidden_features)
        # features = coords
        return self.siren(features)


class MLP(nn.Module):
    def __init__(
        self,
        dim: int,
        out_dim: int = 1,
        mlp_units: List[int] = [64, 64]
        ):
        super().__init__()
        layers = []
        self.input_dim = dim
        self.output_dim = out_dim
        in_dim = dim
        for out_dim in mlp_units:
            layers.append(nn.Linear(in_dim, out_dim))
            # layers.append(nn.Dropout(0.1))
            layers.append(nn.ReLU(inplace=True))
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, self.output_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.tensor):
        return self.model(x)
    

class SimpleCNN(nn.Module):
    def __init__(self, n_layers, ks, in_dim, feature_dim, out_dim):
        super(SimpleCNN, self).__init__()
        self.conv_layers = []
        self.conv_layers.append(nn.Conv2d(in_dim, feature_dim, ks, padding=ks//2))

        for i in range(n_layers-2):
            self.conv_layers.append(nn.Conv2d(feature_dim, feature_dim, ks, padding=ks//2))

        self.conv_layers.append(nn.Conv2d(feature_dim, out_dim, ks, padding=ks//2))
        self.conv_layers = nn.Sequential(*self.conv_layers)

    def forward(self, x):
        return self.conv_layers(x)
    

class LipschitzLinear(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = torch.nn.Parameter(torch.empty((out_features, in_features), requires_grad=True))
        self.bias = torch.nn.Parameter(torch.empty((out_features), requires_grad=True))
        self.c = torch.nn.Parameter(torch.empty((1), requires_grad=True))
        self.softplus = torch.nn.Softplus()
        self.initialize_parameters()

    def initialize_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        self.bias.data.uniform_(-stdv, stdv)

        # compute lipschitz constant of initial weight to initialize self.c
        W = self.weight.data
        W_abs_row_sum = torch.abs(W).sum(1)
        self.c.data = W_abs_row_sum.max() # just a rough initialization

    def get_lipschitz_constant(self):
        return self.softplus(self.c)

    def forward(self, input):
        lipc = self.softplus(self.c)
        scale = lipc / torch.abs(self.weight).sum(1)
        scale = torch.clamp(scale, max=1.0)
        return torch.nn.functional.linear(input, self.weight * scale.unsqueeze(1), self.bias)

class lipmlp(torch.nn.Module):
    def __init__(self, dims):
        """
        dim[0]: input dim
        dim[1:-1]: hidden dims
        dim[-1]: out dim

        assume len(dims) >= 3
        """
        super().__init__()

        self.layers = torch.nn.ModuleList()
        for ii in range(len(dims)-2):
            self.layers.append(LipschitzLinear(dims[ii], dims[ii+1]))

        self.layer_output = LipschitzLinear(dims[-2], dims[-1])
        self.relu = torch.nn.ReLU()

    def get_lipschitz_loss(self):
        loss_lipc = 1.0
        for ii in range(len(self.layers)):
            loss_lipc = loss_lipc * self.layers[ii].get_lipschitz_constant()
        loss_lipc = loss_lipc *  self.layer_output.get_lipschitz_constant()
        return loss_lipc

    def forward(self, x):
        for ii in range(len(self.layers)):
            x = self.layers[ii](x)
            x = self.relu(x)
        return self.layer_output(x)