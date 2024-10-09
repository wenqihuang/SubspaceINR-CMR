import os

# execute python main.py for different files
subject_list = ['CINE_S1_HQ', 'CINE_S3_rad_AA', 'CINE_S2_rad_KH', 'CINE_S4_rad_And', 'CINE_S5_NF', 'CINE_S6_GC', 'CINE_S7_GM', 'CINE_S8_AP']


# try to run "python main.py ++data.subject_name={subject_name}", for each subject_name in subject_list, if it fails, print the error message, and continue to the next subject_name
for subject_name in subject_list:
    try:
        os.system(f"python main.py ++data.subject_name={subject_name}")
    except Exception as e:
        print(f"Error: {e}")
        continue