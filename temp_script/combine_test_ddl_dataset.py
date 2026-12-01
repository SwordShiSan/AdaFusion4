import os
import random
import shutil
from tqdm import tqdm

degradation_types = [
    ["VI_Noise_slight",
     "VI_Noise_moderate",
     "VI_Noise_average",
     "VI_Noise_extreme"],
    ["VI_Over_exposure_slight",
     "VI_Over_exposure_moderate",
     "VI_Over_exposure_average",
     "VI_Over_exposure_extreme"],
    ["VI_Blur_slight",
     "VI_Blur_moderate",
     "VI_Blur_average",
     "VI_Blur_extreme"],
    ["VI_Haze_slight",
     "VI_Haze_moderate",
     "VI_Haze_average",
     "VI_Haze_extreme"],
    ["VI_Rain_slight",
     "VI_Rain_moderate",
     "VI_Rain_average",
     "VI_Rain_extreme"],
    ["VI_Low_light_slight",
     "VI_Low_light_moderate",
     "VI_Low_light_average",
     "VI_Low_light_extreme"],
    ["IR_Low_contrast_slight",
     "IR_Low_contrast_moderate",
     "IR_Low_contrast_average",
     "IR_Low_contrast_extreme"],
    ["IR_Noise_slight",
     "IR_Noise_moderate",
     "IR_Noise_average",
     "IR_Noise_extreme"],
    ["IR_Stripe_noise_slight",
     "IR_Stripe_noise_moderate",
     "IR_Stripe_noise_average",
     "IR_Stripe_noise_extreme"],
]

data_root = "/nas/lailihao103/datasets/DDL-12/"

supported = [".jpg", ".JPG", ".png", ".PNG", ".bmp", 'tif', 'TIF']
for d_types in degradation_types:
    d_type_root = os.path.join(data_root, d_types[0][:-7])
    save_root_vi = os.path.join(d_type_root, "test/Visible")
    save_root_ir = os.path.join(d_type_root, "test/Infrared")
    os.makedirs(save_root_vi, exist_ok=True)
    os.makedirs(save_root_ir, exist_ok=True)
    for d_type in d_types:
        vi_root = os.path.join(d_type_root, d_type, "test/Visible")
        ir_root = os.path.join(d_type_root, d_type, "test/Infrared")
        # 每种类型随机选择25张图像,每种类型的图像名称不一定相同,总共100张
        vi_names = os.listdir(vi_root)
        vi_names = random.sample(vi_names, 25)
        ir_names = os.listdir(ir_root)
        support = ir_names[0][-4:]
        ir_names = [name[:-4] + support for name in vi_names]
        for name in tqdm(vi_names):
            shutil.copy(os.path.join(vi_root, name), os.path.join(save_root_vi, d_type + "_" + name))
        for name in tqdm(ir_names):
            shutil.copy(os.path.join(ir_root, name), os.path.join(save_root_ir, d_type + "_" + name))
        # exit(0)
