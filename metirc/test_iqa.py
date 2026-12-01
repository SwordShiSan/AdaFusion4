import os

import cv2
import numpy as np
import torch
import pyiqa
from PIL import Image
from torchvision import transforms as T
import csv
from tqdm import tqdm

class Evaluator():
    @classmethod
    def input_check(cls, imgF, imgA=None, imgB=None):
        assert type(imgF) == np.ndarray, 'type error'
        assert len(imgF.shape) == 2, 'dimension error'

    @classmethod
    def EN(cls, img):  # entropy
        cls.input_check(img)
        a = np.uint8(np.round(img)).flatten()
        h = np.bincount(a) / a.shape[0]
        return -sum(h * np.log2(h + (h == 0)))

    @classmethod
    def SD(cls, img):
        cls.input_check(img)
        return np.std(img)

    @classmethod
    def SF(cls, img):
        cls.input_check(img)
        return np.sqrt(np.mean((img[:, 1:] - img[:, :-1]) ** 2) + np.mean((img[1:, :] - img[:-1, :]) ** 2))

    @classmethod
    def AG(cls, img):  # Average gradient
        cls.input_check(img)
        Gx, Gy = np.zeros_like(img), np.zeros_like(img)

        Gx[:, 0] = img[:, 1] - img[:, 0]
        Gx[:, -1] = img[:, -1] - img[:, -2]
        Gx[:, 1:-1] = (img[:, 2:] - img[:, :-2]) / 2

        Gy[0, :] = img[1, :] - img[0, :]
        Gy[-1, :] = img[-1, :] - img[-2, :]
        Gy[1:-1, :] = (img[2:, :] - img[:-2, :]) / 2
        return np.mean(np.sqrt((Gx ** 2 + Gy ** 2) / 2))


def compute_metrics_on_folder(img_folder, metrics: list, output_csv='iqa_results.csv', device=None):
    if device is None:
        device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)
    # Load metric objects
    metric_dict = {}
    for m in metrics:
        metric = pyiqa.create_metric(m, device=device, as_loss=False)
        metric_dict[m] = metric

    transform = T.ToTensor()  # 将 PIL 图片映射为 0..1 的 tensor
    results = []
    for fname in tqdm(os.listdir(img_folder)):
        path = os.path.join(img_folder, fname)
        if not (path.lower().endswith('.png') or path.lower().endswith('.jpg') or path.lower().endswith('.jpeg') or path.lower().endswith('.bmp')):
            continue
        try:
            img = Image.open(path).convert('RGB')
        except Exception as e:
            print("Warning: cannot open image:", path, e)
            continue
        img_t = transform(img).unsqueeze(0).to(device)  # shape (1, C, H, W), 0..1
        row = {'image_name': fname}

        # RGB iqa无监督图像质量指标
        for m, metric in metric_dict.items():
            try:
                score = metric(img_t).item()
            except Exception as e:
                print(f"Failed to compute {m} for {fname}: {e}")
                score = None
            row[m] = score

        # Gray fusion无监督融合指标
        img_gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img_gray = img_gray.astype(np.float32)

        row['EN'] = Evaluator.EN(img_gray)
        row['SD'] = Evaluator.SD(img_gray)
        row['SF'] = Evaluator.SF(img_gray)
        row['AG'] = Evaluator.AG(img_gray)

        results.append(row)

    # Write CSV
    # fieldnames = ['image_name'] + metrics
    fieldnames = ['image_name'] + metrics + ['EN', 'SD', 'SF', 'AG']
    if not os.path.exists(os.path.dirname(output_csv)):
        os.makedirs(os.path.dirname(output_csv))
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    print("Saved results to", output_csv)


if __name__ == '__main__':
    # 这里改成你的融合图像文件夹路径
    degradation_types_all_level=[
     "VI_Noise_slight",
     "VI_Noise_moderate",
     "VI_Noise_average",
     "VI_Noise_extreme",
     "VI_Over_exposure_slight",
     "VI_Over_exposure_moderate",
     "VI_Over_exposure_average",
     "VI_Over_exposure_extreme",
     "VI_Blur_slight",
     "VI_Blur_moderate",
     "VI_Blur_average",
     "VI_Blur_extreme",
     "VI_Haze_slight",
     "VI_Haze_moderate",
     "VI_Haze_average",
     "VI_Haze_extreme",
     "VI_Rain_slight",
     "VI_Rain_moderate",
     "VI_Rain_average",
     "VI_Rain_extreme",
     "VI_Low_light_slight",
     "VI_Low_light_moderate",
     "VI_Low_light_average",
     "VI_Low_light_extreme",
     "VI_Haze_Low",
     "VI_Noise_Low",
     "VI_Rain_Haze",
     "llsn",
     "oelc",
     "rhrn",
     "IR_Low_contrast_slight",
     "IR_Low_contrast_moderate",
     "IR_Low_contrast_average",
     "IR_Low_contrast_extreme",
     "IR_Noise_slight",
     "IR_Noise_moderate",
     "IR_Noise_average",
     "IR_Noise_extreme",
     "IR_Stripe_noise_slight",
     "IR_Stripe_noise_moderate",
     "IR_Stripe_noise_average",
     "IR_Stripe_noise_extreme",
    ]

    choose_degradation_types_all=[
        "VI_Noise",
        "VI_Over_exposure",
        "VI_Blur",
        "VI_Haze",
        "VI_Rain",
        "VI_Low_light",
        "VI_Haze_Low",
        "VI_Noise_Low",
        "VI_Rain_Haze",
        "llsn",
        "oelc",
        "rhrn",
        "IR_Low_contrast",
        "IR_Noise",
        "IR_Stripe_noise",
        "MSRS",
        "FMB",
        "LLVIP",
        "M3FD"
    ]

    choose_degradation_types=[
        "MSRS",
        "FMB",
        "LLVIP",
        "M3FD"
    ]

    choose_degradation_types=[
        "llsn",
        "oelc",
        "FMB",
    ]
    
    choose_degradation_types = choose_degradation_types_all

    # choose_degradation_types=[
    #     "LLVIP",
    #     "M3FD"
    # ]

    # 1.对比方法
    # test_folder = '/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/DeFusion'
    # test_folder = '/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/MetaFusion'
    # test_folder = '/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/CAF_IVIF'
    # test_folder = '/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/EMMA'
    # test_folder = '/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/Text-DiFuse'
    # test_folder = '/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/TextIF'
    # test_folder = '/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/Mask-DiFuser'
    # test_folder = '/nas/lailihao103/projects/AdaFusion_FusionCompare/AAACompareData/ControlFusion'
    # method = test_folder.split("/")[-1]

    # 2.自己方法
    test_folder = '/nas/lailihao103/projects/AdaFusion4/experiments/test/20261111-071120_DualMoEEncoder_MoECrossFusionDecoder_4_1_RUM_TUM_FreqSoft'
    method = "Ours/DualMoEEncoder_MoECrossFusionDecoder_4_1_RUM_TUM_FreqSoft"

    # 想计算的指标列表
    metrics = ['niqe', 'brisque', 'musiq', 'clipiqa+', 'tres', 'piqe']
    # metrics = ['niqe', 'brisque', 'musiq', 'clipiqa+','QualiCLIP','TOPIQ', 'tres', 'piqe']

    # for degradation_type in choose_degradation_types_all:
    for degradation_type in choose_degradation_types:
        img_folder=os.path.join(test_folder,degradation_type)
        output_csv = os.path.join("/nas/lailihao103/projects/AdaFusion4/metirc/iqa/", method, img_folder.split('/')[-1] + '.csv')
        compute_metrics_on_folder(img_folder, metrics, output_csv=output_csv,device=torch.device('cuda:1' if torch.cuda.is_available() else 'cpu'))
