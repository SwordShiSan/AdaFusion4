import datetime
from torchvision.transforms import functional as F
from model.AdaFusion import AdaFusion as create_model
import os
import numpy as np
from PIL import Image
import cv2
import torch
import time
import argparse
from tqdm import tqdm

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def main(args):
    # --- Configuration Section ---
    # All parameters are defined here instead of using command-line arguments.
    test_all_folder_path = []
    test_root_name = "test"  # test / val
    suffix_vi = "Visible" if args.test_ddl else "vis"  # vis / Visible
    suffix_ir = "Infrared" if args.test_ddl else "inf"  # inf/ Infrared

    if args.test_ddl:
        # test_all_folder_path.append(args.vi_noise_slight_path)
        # test_all_folder_path.append(args.vi_noise_moderate_path)
        # test_all_folder_path.append(args.vi_noise_average_path)
        # test_all_folder_path.append(args.vi_noise_serious_path)
        # test_all_folder_path.append(args.over_exposure_slight_path)
        # test_all_folder_path.append(args.over_exposure_moderate_path)
        # test_all_folder_path.append(args.over_exposure_average_path)
        # test_all_folder_path.append(args.over_exposure_serious_path)
        # test_all_folder_path.append(args.vi_blur_slight_path)
        # test_all_folder_path.append(args.vi_blur_moderate_path)
        # test_all_folder_path.append(args.vi_blur_average_path)
        # test_all_folder_path.append(args.vi_blur_serious_path)
        # test_all_folder_path.append(args.vi_haze_slight_path)
        # test_all_folder_path.append(args.vi_haze_moderate_path)
        # test_all_folder_path.append(args.vi_haze_average_path)
        # test_all_folder_path.append(args.vi_haze_serious_path)
        # test_all_folder_path.append(args.vi_rain_slight_path)
        # test_all_folder_path.append(args.vi_rain_moderate_path)
        # test_all_folder_path.append(args.vi_rain_average_path)
        # test_all_folder_path.append(args.vi_rain_serious_path)
        # test_all_folder_path.append(args.vi_low_light_slight_path)
        # test_all_folder_path.append(args.vi_low_light_moderate_path)
        # test_all_folder_path.append(args.vi_low_light_average_path)
        # test_all_folder_path.append(args.vi_low_light_serious_path)
        # test_all_folder_path.append(args.vi_haze_low_path)
        # test_all_folder_path.append(args.vi_noise_low_path)
        # test_all_folder_path.append(args.vi_rain_haze_path)
        # test_all_folder_path.append(args.llsn)
        # test_all_folder_path.append(args.oelc)
        # test_all_folder_path.append(args.rhrn)
        # test_all_folder_path.append(args.ir_low_contrast_slight_path)
        # test_all_folder_path.append(args.ir_low_contrast_moderate_path)
        # test_all_folder_path.append(args.ir_low_contrast_average_path)
        # test_all_folder_path.append(args.ir_low_contrast_serious_path)
        # test_all_folder_path.append(args.ir_noise_slight_path)
        # test_all_folder_path.append(args.ir_noise_moderate_path)
        # test_all_folder_path.append(args.ir_noise_average_path)
        # test_all_folder_path.append(args.ir_noise_serious_path)
        # test_all_folder_path.append(args.ir_stripe_noise_slight_path)
        # test_all_folder_path.append(args.ir_stripe_noise_moderate_path)
        # test_all_folder_path.append(args.ir_stripe_noise_average_path)
        # test_all_folder_path.append(args.ir_stripe_noise_serious_path)
        #
        # # 选择性测试几项,看效果
        # test_all_folder_path = [args.vi_noise_average_path,
        #                         args.vi_rain_average_path,
        #                         args.vi_haze_low_path,
        #                         args.ir_stripe_noise_average_path]

        # 测试总的数据集;4种程度退化取平均
        test_all_folder_path.append(args.vi_noise)
        test_all_folder_path.append(args.over_exposure)
        test_all_folder_path.append(args.vi_blur)
        test_all_folder_path.append(args.vi_haze)
        test_all_folder_path.append(args.vi_rain)
        test_all_folder_path.append(args.vi_low_light)
        test_all_folder_path.append(args.vi_haze_low_path)
        test_all_folder_path.append(args.vi_noise_low_path)
        test_all_folder_path.append(args.vi_rain_haze_path)
        test_all_folder_path.append(args.llsn)
        test_all_folder_path.append(args.oelc)
        test_all_folder_path.append(args.rhrn)
        test_all_folder_path.append(args.ir_low_contrast)
        test_all_folder_path.append(args.ir_noise)
        test_all_folder_path.append(args.ir_stripe_noise)

        # 选择性测试几项,看效果
        # test_all_folder_path = [args.vi_noise,
        #                         args.vi_rain,
        #                         args.vi_haze_low_path,
        #                         args.ir_stripe_noise]

        # test_all_folder_path = [args.llsn,
        #                         # args.oelc
        #                         ]
    else:
        test_all_folder_path.append(args.msrs_dataset_path)
        test_all_folder_path.append(args.fmb_dataset_path)
        test_all_folder_path.append(args.m3fd_dataset_path)
        test_all_folder_path.append(args.llvip_dataset_path)

        # 选择性测试几项,看效果
        # test_all_folder_path = [args.msrs_dataset_path,
        #                         args.fmb_dataset_path]

        # test_all_folder_path = [args.fmb_dataset_path]

    test_date = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    model_name = f"{test_date}_{args.model_name}" if args.model_name else args.weights_path.split("/")[-3]
    save_root = f'./experiments/test/{model_name}'
    device_name = 'cuda'

    # Set the visible GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id

    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Begin to run!")
    with torch.no_grad():
        checkpoint = torch.load(args.weights_path, map_location=device)
        checkpoint_args = checkpoint.get('args')
        if isinstance(checkpoint_args, dict):
            experiment_version = checkpoint_args.get('experiment_version', 'version2')
        else:
            experiment_version = getattr(checkpoint_args, 'experiment_version', 'version2')
        model = create_model()
        model.set_experiment_version(experiment_version)
        model = model.to(device)
        model.load_state_dict(checkpoint['model'])
        model.eval()

    supported = [".jpg", ".JPG", ".png", ".PNG", ".bmp", 'tif', 'TIF']
    for dataset_path in test_all_folder_path:
        print("=" * 80)
        print("test dataset: ", dataset_path.split("/")[-1])
        save_path = os.path.join(save_root, dataset_path.split("/")[-1])
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        dataset_path = os.path.join(dataset_path, test_root_name)

        visible_root = os.path.join(dataset_path, suffix_vi)
        infrared_root = os.path.join(dataset_path, suffix_ir)

        visible_path = [os.path.join(visible_root, i) for i in os.listdir(visible_root)
                        if os.path.splitext(i)[-1] in supported]
        infrared_path = [os.path.join(infrared_root, i) for i in os.listdir(infrared_root)
                         if os.path.splitext(i)[-1] in supported]

        visible_path.sort()
        infrared_path.sort()

        print(f"Found {len(visible_path)} visible images and {len(infrared_path)} infrared images.")
        assert len(visible_path) == len(infrared_path), "The number of source images does not match!"

        # ================== Inference and Timing ==================
        total_time = 0.0
        num_samples = len(visible_path)
        if num_samples == 0:
            print("No images to process. Exiting.")
            return

        # Create CUDA events for accurate timing on GPU
        if device.type == 'cuda':
            starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        for i in tqdm(range(num_samples)):
            ir_path = infrared_path[i]
            vi_path = visible_path[i]
            img_name = os.path.basename(vi_path)

            ir = Image.open(ir_path).convert(mode="RGB")
            vi = Image.open(vi_path).convert(mode="RGB")

            # Using original size
            ir_tensor = F.to_tensor(ir).unsqueeze(0).to(device)
            vi_tensor = F.to_tensor(vi).unsqueeze(0).to(device)
            print(ir_tensor.shape)
            print(vi_tensor.shape)

            with torch.no_grad():
                # --- Start Timer ---
                if device.type == 'cuda':
                    starter.record()
                else:
                    start_time = time.time()

                fused_tensor, balance_loss = model(vi_tensor, ir_tensor)
                # from thop import profile
                # flops, params = profile(model, inputs=(vi_tensor, ir_tensor))
                # print('F_FLOPs = ' + str(format(flops / 1000 ** 3, '.3f')) + 'G')
                # print('F_Params = ' + str(format(params / 1000 ** 2, '.3f')) + 'M')
                # break
                # F_FLOPs = 1824.703G
                # F_Params = 71.240M

                # --- End Timer ---
                if device.type == 'cuda':
                    ender.record()
                    torch.cuda.synchronize()  # Wait for GPU to finish
                    elapsed_time = starter.elapsed_time(ender) / 1000.0  # Convert to seconds
                else:
                    end_time = time.time()
                    elapsed_time = end_time - start_time

                total_time += elapsed_time

                # --- Process and Save Output ---
                fused_img_Y = tensor2numpy(fused_tensor)
                save_pic(fused_img_Y, save_path, img_name)

            # print(f"Processed and saved {img_name} | Time: {elapsed_time:.4f}s")

        # --- Final Average Time Calculation ---
        if num_samples > 0:
            avg_time = total_time / num_samples
            print("\n-------------------------------------------")
            print(f"Average inference time: {avg_time:.4f} seconds")
            print("-------------------------------------------\n")
        print(f"Finish! The results are saved in {save_path}")
        print("=" * 80)


def tensor2numpy(img_tensor):
    img = img_tensor.squeeze(0).cpu().detach().numpy()
    img = np.transpose(img, [1, 2, 0])
    return img


def save_pic(outputpic, path, index: str):
    # Clip and convert to uint8 format
    outputpic = np.clip(outputpic * 255, 0, 255).astype(np.uint8)
    # Convert from RGB (used by PyTorch/PIL) to BGR (used by OpenCV)
    outputpic_bgr = cv2.cvtColor(outputpic, cv2.COLOR_RGB2BGR)
    save_path = os.path.join(path, os.path.splitext(index)[0] + ".png")
    cv2.imwrite(save_path, outputpic_bgr)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # 1.如果测试DDL数据集全部15种类型,ControlFusion只测了12种
    # 论文没有
    parser.add_argument('--vi_noise', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Noise")
    parser.add_argument('--vi_noise_slight_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Noise/VI_Noise_slight")
    parser.add_argument('--vi_noise_moderate_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Noise/VI_Noise_moderate")
    parser.add_argument('--vi_noise_average_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Noise/VI_Noise_average")
    parser.add_argument('--vi_noise_serious_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Noise/VI_Noise_extreme")

    parser.add_argument('--over_exposure', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Over_exposure")
    parser.add_argument('--over_exposure_slight_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Over_exposure/VI_Over_exposure_slight")
    parser.add_argument('--over_exposure_moderate_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Over_exposure/VI_Over_exposure_moderate")
    parser.add_argument('--over_exposure_average_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Over_exposure/VI_Over_exposure_average")
    parser.add_argument('--over_exposure_serious_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Over_exposure/VI_Over_exposure_extreme")

    parser.add_argument('--vi_blur', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Blur")
    parser.add_argument('--vi_blur_slight_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Blur/VI_Blur_slight")
    parser.add_argument('--vi_blur_moderate_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Blur/VI_Blur_moderate")
    parser.add_argument('--vi_blur_average_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Blur/VI_Blur_average")
    parser.add_argument('--vi_blur_serious_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Blur/VI_Blur_extreme")

    # 论文没有
    parser.add_argument('--vi_haze', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Haze")
    parser.add_argument('--vi_haze_slight_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Haze/VI_Haze_slight")
    parser.add_argument('--vi_haze_moderate_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Haze/VI_Haze_moderate")
    parser.add_argument('--vi_haze_average_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Haze/VI_Haze_average")
    parser.add_argument('--vi_haze_serious_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Haze/VI_Haze_extreme")

    parser.add_argument('--vi_rain', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Rain")
    parser.add_argument('--vi_rain_slight_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Rain/VI_Rain_slight")
    parser.add_argument('--vi_rain_moderate_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Rain/VI_Rain_moderate")
    parser.add_argument('--vi_rain_average_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Rain/VI_Rain_average")
    parser.add_argument('--vi_rain_serious_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Rain/VI_Rain_extreme")

    parser.add_argument('--vi_low_light', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Low_light")
    parser.add_argument('--vi_low_light_slight_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Low_light/VI_Low_light_slight")
    parser.add_argument('--vi_low_light_moderate_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Low_light/VI_Low_light_moderate")
    parser.add_argument('--vi_low_light_average_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Low_light/VI_Low_light_average")
    parser.add_argument('--vi_low_light_serious_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Low_light/VI_Low_light_extreme")

    # 论文没有
    parser.add_argument('--vi_haze_low_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Haze_Low")
    parser.add_argument('--vi_noise_low_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Noise_Low")
    parser.add_argument('--vi_rain_haze_path', type=str, default="/nas/lailihao103/datasets/DDL-12/VI_Rain_Haze")
    parser.add_argument('--llsn', type=str, default="/nas/lailihao103/datasets/DDL-12/llsn")
    parser.add_argument('--oelc', type=str, default="/nas/lailihao103/datasets/DDL-12/oelc")
    parser.add_argument('--rhrn', type=str, default="/nas/lailihao103/datasets/DDL-12/rhrn")

    parser.add_argument('--ir_low_contrast', type=str, default="/nas/lailihao103/datasets/DDL-12/IR_Low_contrast")
    parser.add_argument('--ir_low_contrast_slight_path', type=str, default="/nas/lailihao103/datasets/DDL-12/IR_Low_contrast/IR_Low_contrast_slight")
    parser.add_argument('--ir_low_contrast_moderate_path', type=str, default="/nas/lailihao103/datasets/DDL-12/IR_Low_contrast/IR_Low_contrast_moderate")
    parser.add_argument('--ir_low_contrast_average_path', type=str, default="/nas/lailihao103/datasets/DDL-12/IR_Low_contrast/IR_Low_contrast_average")
    parser.add_argument('--ir_low_contrast_serious_path', type=str, default="/nas/lailihao103/datasets/DDL-12/IR_Low_contrast/IR_Low_contrast_extreme")

    parser.add_argument('--ir_noise', type=str, default="/nas/lailihao103/datasets/DDL-12/IR_Noise")
    parser.add_argument('--ir_noise_slight_path', type=str, default="/nas/lailihao103/datasets/DDL-12/IR_Noise/IR_Noise_slight")
    parser.add_argument('--ir_noise_moderate_path', type=str, default="/nas/lailihao103/datasets/DDL-12/IR_Noise/IR_Noise_moderate")
    parser.add_argument('--ir_noise_average_path', type=str, default="/nas/lailihao103/datasets/DDL-12/IR_Noise/IR_Noise_average")
    parser.add_argument('--ir_noise_serious_path', type=str, default="/nas/lailihao103/datasets/DDL-12/IR_Noise/IR_Noise_extreme")

    parser.add_argument('--ir_stripe_noise', type=str, default="/nas/lailihao103/datasets/DDL-12/IR_Stripe_noise")
    parser.add_argument('--ir_stripe_noise_slight_path', type=str, default="/nas/lailihao103/datasets/DDL-12/IR_Stripe_noise/IR_Stripe_noise_slight")
    parser.add_argument('--ir_stripe_noise_moderate_path', type=str, default="/nas/lailihao103/datasets/DDL-12/IR_Stripe_noise/IR_Stripe_noise_moderate")
    parser.add_argument('--ir_stripe_noise_average_path', type=str, default="/nas/lailihao103/datasets/DDL-12/IR_Stripe_noise/IR_Stripe_noise_average")
    parser.add_argument('--ir_stripe_noise_serious_path', type=str, default="/nas/lailihao103/datasets/DDL-12/IR_Stripe_noise/IR_Stripe_noise_extreme")

    parser.add_argument('--msrs_dataset_path', type=str, default="/nas/lailihao103/datasets/MSRS")
    parser.add_argument('--fmb_dataset_path', type=str, default="/nas/lailihao103/datasets/FMB")
    parser.add_argument('--llvip_dataset_path', type=str, default="/nas/lailihao103/datasets/LLVIP")
    parser.add_argument('--m3fd_dataset_path', type=str, default="/nas/lailihao103/datasets/M3FD")

    parser.add_argument('--test_ddl', type=bool, default=False, help="DDL:True,Other Dataset:False")
    parser.add_argument('--gpu_id', type=str, default='6', help='device id (i.e. 0, 1, 2 or 3)')

    parser.add_argument('--weights_path', type=str, default='/nas/lailihao103/projects/AdaFusion4/experiments/train/20261111-071120_DualMoEEncoder_MoECrossFusionDecoder_4_1_RUM_TUM_FreqSoft/weights/checkpoint.pth', help='')
    parser.add_argument('--model_name', type=str, default=None, help='set None means according from weights_path')

    opt = parser.parse_args()

    main(opt)
