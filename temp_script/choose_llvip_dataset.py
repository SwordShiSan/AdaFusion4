import os
import shutil
import random

llvip_root = "/nas/lailihao103/datasets/LLVIP/"
src_folder = "test"
target_folder = "test_choose"

file_names = os.listdir(os.path.join(llvip_root, src_folder, "vis"))
choose_100_file_names = random.sample(file_names, k=100)

for name in choose_100_file_names:
    shutil.copy(os.path.join(llvip_root, src_folder, "vis", name), os.path.join(llvip_root, target_folder, "vis", name))
    shutil.copy(os.path.join(llvip_root, src_folder, "inf", name), os.path.join(llvip_root, target_folder, "inf", name))
