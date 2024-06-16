import torch
import torchkbnufft as tkbn
import medutils.visualization as mvs
from utils import NUFFT, NUFFTAdjoint

class TempFFTOperator(object):
    def forward(self, x):
        #return np.fft.fft(x, axis=0, norm='ortho')
        # return torch.fft.fftshift(torch.fft.fft(torch.fft.fftshift(x, dim=0), dim=0, norm='ortho'), dim=0)
        return torch.fft.fftshift(torch.fft.fft(x, dim=0, norm='ortho'), dim=0)

    def adjoint(self, x):
        # return np.fft.ifft(x, axis=0, norm='ortho')
        # return torch.fft.ifftshift(torch.fft.ifft(torch.fft.ifftshift(x, dim=0), dim=0, norm='ortho'), dim=0)
        return torch.fft.ifft(torch.fft.ifftshift(x, dim=0), dim=0, norm='ortho')

class Identity(object):
    def forward(self, x):
        return x

    def adjoint(self, x):
        return x

class LplusS(object):
    def __init__(self, op, op_adj, op_temp, max_iter, lambda_L, lambda_S, gamma=1, tol=0.0025):
        self.op_temp = op_temp
        self.op = op
        self.op_adj = op_adj
        self.max_iter = max_iter
        self.lambda_L = lambda_L
        self.lambda_S = lambda_S
        self.gamma = gamma
        self.tol = tol

    def solve(self, y, csm, traj, dcf):
        # M = self.op.adjoint(y)
        # y.shape = [nslc, nt, nc, nspokes*nFE]
        # csm.shape = [nslc, nc, nx, ny]
        # traj.shape = [nslc, nt, 2, nspokes*nFE]
        # dcf.shape = [nslc, nt, 1, nspokes*nFE]

        M = self.op_adj(y, csm, traj, dcf).squeeze(1)
        nt, nx, ny = M.shape
        M = torch.reshape(M, (nt, nx*ny))
        # M0 = np.zeros_like(M)
        M0 = torch.zeros_like(M)
        # assert M.ndim == 3
        # nt, ny, nx = M.shape
        Lpre = M.clone()
        S = torch.zeros_like(Lpre)

        it = 0

        while it < self.max_iter and torch.linalg.norm((M-M0).flatten()) > self.tol * torch.linalg.norm(M0.flatten()):
            # Low-rank update
            M0 = M.clone()
            # tmp = torch.reshape(M - S, (nt, nx * ny))
            u, s, vh = torch.linalg.svd((M - S), full_matrices=False)

            # Soft-Thresholding of singular values
            s = torch.relu(s - s[0] * self.lambda_L)

            # Update low-rank component
            s = torch.diag_embed(s).type(u.dtype)
            L = torch.mm(torch.mm(u, s), vh)

            # Sparse update
            S = self.op_temp.forward(torch.reshape(M - Lpre, (nt, nx, ny)))
            S = torch.relu(torch.abs(S) - self.lambda_S) * (S / (1e-10 + torch.abs(S)))
            S = self.op_temp.adjoint(S)
            S = torch.reshape(S, (nt, nx*ny))
            # S = torch.max(torch.abs(S), torch.scalar_tensor(self.lambda_S, device=S.device).expand_as(S)) * S / (torch.abs(S) + 1e-10)
        
            # Data consistency
            resk = self.op_adj(self.op(torch.reshape(L + S, (nt, 1, nx, ny)),  csm, traj, dcf) -  y,  csm, traj, dcf).squeeze(1)
            M = L + S - self.gamma * torch.reshape(resk, (nt, nx * ny))

            Lpre = L.clone()
            it += 1

        L = torch.reshape(L, (nt, nx, ny))
        S = torch.reshape(S, (nt, nx, ny))
        M = torch.reshape(M, (nt, nx, ny))
        return L, S, M
    

def ls_reconstruction(kdata, traj, csm, nufft_config, recon_config):
    lambda_L = recon_config['lambda_L']
    lambda_S = recon_config['lambda_S']
    max_iter = recon_config['max_iter']
    gamma = recon_config['gamma']
    tol = recon_config['tol']
    
    nt, nc, nspokes, nFE = kdata.shape

    kdata = kdata.reshape(nt, nc, nspokes*nFE)    # (nt, nc, nspokes*nFE)
    traj = traj.reshape(nt, 2, nspokes*nFE)        # (nt, 2, nspokes*nFE)

    im_size = [nufft_config['img_dim'], nufft_config['img_dim']]

    csm = mvs.center_crop(csm, im_size)

    # define the NUFFT operators and temporal FFT operator
    op = NUFFT(nufft_config).to('cuda')
    op_adj = NUFFTAdjoint(nufft_config).to('cuda')
    op_temp = TempFFTOperator()

    kdata = kdata.cuda()
    traj = traj.cuda()
    csm = csm.cuda()

    dcomp = tkbn.calc_density_compensation_function(ktraj=traj, im_size=im_size, num_iterations=5)

    # L+S reconstruction for low resolution data
    LS = LplusS(op=op,op_adj=op_adj, op_temp=op_temp, max_iter=max_iter, lambda_L=lambda_L, lambda_S=lambda_S, gamma=gamma, tol=tol)
    L, S, M = LS.solve(kdata*torch.sqrt(dcomp), csm, traj, dcomp)

    return M