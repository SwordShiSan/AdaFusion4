import cv2
import numpy as np
import matplotlib.pyplot as plt

def fft_visualization(img_path,camp, resize=None, eps=1e-8):
    """
    Args:
        img_path: path to image
        resize: tuple (H, W) or None
        eps: numerical stability
    Returns:
        log-magnitude FFT visualization (normalized)
    """

    # 1. Read image as grayscale
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {img_path}")

    if resize is not None:
        img = cv2.resize(img, resize)

    img = img.astype(np.float32)

    # 2. FFT
    fft = np.fft.fft2(img)
    fft_shift = np.fft.fftshift(fft)

    # 3. Magnitude spectrum
    magnitude = np.abs(fft_shift)

    # 4. Log scaling (very important)
    log_magnitude = np.log(magnitude + eps)

    # 5. Normalize for visualization
    log_magnitude -= log_magnitude.min()
    log_magnitude /= log_magnitude.max() + eps

    log_mag = (log_magnitude * 255).astype(np.uint8)

    # 5. Apply colormap (OpenCV handles size exactly)
    color_map = cv2.applyColorMap(log_mag, cv2.COLORMAP_MAGMA)

    # 6. Save EXACT size image
    cv2.imwrite("fft_"+img_path, color_map)

    # Save colored visualization
    # plt.figure(figsize=(6.4, 5.12))
    # plt.imshow(log_magnitude, cmap=camp)
    # plt.axis('off')
    # plt.tight_layout()
    # plt.savefig("fft_"+img_path, dpi=100, bbox_inches='tight', pad_inches=0)
    # plt.close()

    return log_magnitude

if __name__ == '__main__':
    # Paths to your images
    vis_path = "010201_vis.jpg"
    ir_path = "010201_inf.png"
    fus_path = "010201_fusion.png"

    # Generate three FFT visualizations
    vis_fft=fft_visualization(vis_path, camp='magma')
    ir_fft=fft_visualization(ir_path,  camp='magma')
    fus_fft=fft_visualization(fus_path, camp='magma')

    # Plot as one row (论文用)
    plt.figure(figsize=(9, 3))

    plt.subplot(1, 3, 1)
    plt.imshow(vis_fft, cmap='magma')
    plt.title("Visible (FFT)")
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(ir_fft, cmap='magma')
    plt.title("Infrared (FFT)")
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(fus_fft, cmap='magma')
    plt.title("Fused (FFT)")
    plt.axis('off')

    plt.tight_layout()
    plt.savefig("figure2a_fft.png", dpi=300, bbox_inches='tight')
    plt.show()
