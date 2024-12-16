import os
from glob import glob
import subprocess

# get subject list from the data folder
data_folder = '/home/wenqi/Data1/kcl_noncartesian/CINE/data/'
subject_list = glob(data_folder + 'CINE_*')
subject_list = [os.path.basename(subject) for subject in subject_list]

print(f'Found {len(subject_list)} subjects in the data folder')
print(subject_list)

# execute python main.py for different files
# subject_list = ['CINE_S1_HQ', 'CINE_S3_rad_AA', 'CINE_S2_rad_KH', 'CINE_S4_rad_And', 'CINE_S5_NF', 'CINE_S6_GC', 'CINE_S7_GM', 'CINE_S8_AP']
# subject_list = ['CINE_S4_GN_GN']

# try to run "python main.py ++data.subject_name={subject_name}", for each subject_name in subject_list, if it fails, print the error message, and continue to the next subject_name
for subject_name in subject_list:
    try:
        subprocess.run(
            [
                # "python", "main.py", "--config-name", "config_kcl_cmr_subspace_inr", 
                "python", "load_model.py", "--config-name", "config_kcl_cmr_subspace_inr", 
                f"++data.subject_name={subject_name}", 
                "++comments=batch_validate_no_pretrain",
                "++lowres_bases.enabled=false",
                "++training.n_epochs_freeze_temporal=0",
                "++training.jointtrain.n_epochs_freeze_temporal=0",
                "++training.jointtrain.optimizer.spatial_lr=1e-4",
                "++training.jointtrain.optimizer.temporal_lr=1e-4",
                
                # "++lowres_bases.lambda_tv=0.06", 
                # "++lowres_bases.lambda_tv=0.03", 
                "++lowres_bases.bin_size=10",
                "++network.n_components=6",
                "++training.t_reg_weight=0",
                "++training.s_reg_weight=0",
            ],
            check=True
        )
    except KeyboardInterrupt:
        print("Keyboard interrupt received, canceling all jobs.")
        break
    except subprocess.CalledProcessError as e:
        print(f"Error: {e}")
        continue