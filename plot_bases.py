import numpy as np
import matplotlib.pyplot as plt
import torch
from models.subspace_inr import get_model
import hydra

case = 'CINE_S4_GN_GN'
epochs = [0, 150]

@hydra.main(version_base=None, config_path='configs', config_name='config_kcl_cmr_subspace_inr') 
def main(cfg):
    device = torch.device('cuda')
    cfg_spatial = cfg.network.spatial
    cfg_temporal = cfg.network.temporal

    nt = 100
    nFE = 160
    t = torch.linspace(-1, 1, nt, device=device)[:, None]  # (nt, 1)
    xy_coords = torch.stack(
        torch.meshgrid(
            torch.linspace(-1, 1, nFE, device=device) / 1.6,
            torch.linspace(-1, 1, nFE, device=device) / 1.6
        ), dim=-1).reshape(-1, 2)  # (nFE*nFE, 2)

    # Set up the 2x3 subplots for temporal bases
    fig_temporal, axes_temporal = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    axes_temporal = axes_temporal.flatten()  # Flatten for easier indexing

    # Set up the 2x6 subplots for spatial bases
    fig_spatial, axes_spatial = plt.subplots(2, 6, figsize=(20, 7.4), sharex=True)
    axes_spatial = axes_spatial.flatten()

    for row, epoch in enumerate(epochs):
        model_file = f'checkpoints/kcl_cmr/subspace_inr/{case}/checkpoint_{epoch}.pt'
        
        # Load the models for each epoch
        model_spatial = get_model(cfg_spatial.in_dim, cfg_spatial.n_components, cfg_spatial.encoding, cfg_spatial.model_type, cfg_spatial.hidden_dims).to(device)
        model_temporal = get_model(cfg_temporal.in_dim, cfg_temporal.n_components, cfg_temporal.encoding, cfg_temporal.model_type, cfg_temporal.hidden_dims).to(device)
        
        checkpoint = torch.load(model_file)
        model_spatial.load_state_dict(checkpoint['model_spatial'])
        model_temporal.load_state_dict(checkpoint['model_temporal'])
        model_spatial.eval()
        model_temporal.eval()
        print(f'Loaded model from {model_file}')
        
        # Generate temporal bases and take magnitude
        t_bases = torch.abs(model_temporal(t))  # Take magnitude of complex values
        t_bases = t_bases.reshape(nt, -1).detach().cpu().numpy()  # (nt, n_components)
        
        # Plot temporal bases in the 2x3 grid
        for i in range(min(6, t_bases.shape[1])):  # Limit to 6 components
            axes_temporal[i].plot(np.linspace(0,1,nt), t_bases[:, i], label=f'Epoch {epoch}')
            axes_temporal[i].legend(loc='upper right')
            axes_temporal[i].set_ylabel(f'Component {i+1}', fontsize=14)
            axes_temporal[i].set_xlim([0, 1])
            axes_temporal[i].set_ylim(bottom=0, top=1.3*t_bases[:, i].max())
            axes_temporal[i].grid()

        # Generate spatial bases and take magnitude
        spatial_bases = torch.abs(model_spatial(xy_coords))  # Take magnitude of complex values
        spatial_bases = spatial_bases.reshape(nFE, nFE, -1).detach().cpu().numpy()  # (nFE, nFE, n_components)

        # Plot spatial bases in the 2x6 grid in grayscale
        for i in range(min(6, spatial_bases.shape[2])):  # Limit to 6 components per epoch row
            ax = axes_spatial[row * 6 + i]  # Place first epoch in first row, second in second
            ax.imshow(spatial_bases[:, :, i], cmap='gray')  # Display in grayscale
            # ax.axis('off')  # Hide axes for a cleaner look
            ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)


            # Add the epoch label on the left of the row
            if i == 0:
                ax.set_ylabel(f'Epoch {epoch}', fontsize=14, rotation=90, labelpad=10, va='center')

    # Add component number labels at the top of each column
    for i in range(6):
        axes_spatial[i].set_title(f'Component {i+1}', fontsize=14)

    # Final adjustments for the plots
    for i in range(3):
        axes_temporal[i + 3].set_xlabel('Time')  # Label x-axis on bottom row only

    fig_temporal.suptitle('Temporal bases (Magnitude)', fontsize=16)
    fig_spatial.suptitle('Spatial bases (Normalized magnitude)', fontsize=16)
    
    plt.tight_layout()
    fig_temporal.tight_layout(rect=[0, 0.0, 1, 1])
    fig_spatial.tight_layout(rect=[0, 0.0, 1, 1])

    # Save and show plots
    # fig_temporal.savefig(f'bases_t_{case}_all_epochs.png')
    # fig_spatial.savefig(f'bases_s_{case}_all_epochs.png')
    # plt.show()
    fig_temporal.savefig(f'bases_t_{case}.pdf')
    fig_spatial.savefig(f'bases_s_{case}.pdf')

if __name__ == '__main__':
    main()
