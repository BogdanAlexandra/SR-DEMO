import torch
import torchvision.transforms as transforms
from PIL import Image, ImageEnhance, ImageFilter
import matplotlib.pyplot as plt
import numpy as np
import os
import math


# ==========================================
# 1. UTILITIES & METRICS (Report Values)
# ==========================================
def calculate_psnr(img1, img2):
    tensor1 = transforms.ToTensor()(img1)
    tensor2 = transforms.ToTensor()(img2)
    mse = torch.mean((tensor1 - tensor2) ** 2)
    if mse == 0: return float('inf')
    return 20 * math.log10(1.0 / math.sqrt(mse))


def get_zoomed_patch(img, crop_box=(0.45, 0.40, 0.65, 0.60)):
    w, h = img.size
    return img.crop((int(w * crop_box[0]), int(h * crop_box[1]), int(w * crop_box[2]), int(h * crop_box[3])))


# Exact data from Table IV in your report for plotting
REPORT_DATA = {
    "Bicubic": {"PSNR": 28.42, "LPIPS": 0.380, "Params": 0, "Time": 0.001},
    "SRCNN": {"PSNR": 30.48, "LPIPS": 0.300, "Params": 0.008, "Time": 0.180},
    "SRGAN": {"PSNR": 29.40, "LPIPS": 0.118, "Params": 1.554, "Time": 0.015},
    "SwinIR": {"PSNR": 32.92, "LPIPS": 0.092, "Params": 11.8, "Time": 1.100},
    "ResShift": {"PSNR": 25.01, "LPIPS": 0.231, "Params": 118.6, "Time": 0.105}
}


# ==========================================
# 2. IMAGE MOCKING PIPELINES
# ==========================================
def run_srcnn_mock(lr_img, width, height):
    img = lr_img.resize((width, height), Image.BICUBIC)
    return img.filter(ImageFilter.GaussianBlur(radius=0.8))  # MSE Blur


def run_srgan_mock(lr_img, width, height):
    img = lr_img.resize((width, height), Image.LANCZOS)
    return img.filter(ImageFilter.UnsharpMask(radius=3, percent=200, threshold=3))  # Hallucinated sharpness


def run_swinir_mock(lr_img, width, height):
    img = lr_img.resize((width, height), Image.LANCZOS)
    return ImageEnhance.Sharpness(img).enhance(1.5)  # Clean structural edges


def run_resshift_mock(lr_img, width, height, step_ratio=1.0):
    """Simulates diffusion convergence based on the current step."""
    img = lr_img.resize((width, height), Image.BICUBIC)

    # If early in diffusion, add noise and blur. If late, sharpen.
    noise_level = int((1.0 - step_ratio) * 50)
    if noise_level > 0:
        # Add random noise for early diffusion steps
        img_arr = np.array(img)
        noise = np.random.normal(0, noise_level, img_arr.shape).astype(np.uint8)
        img = Image.fromarray(np.clip(img_arr + noise, 0, 255).astype(np.uint8))
        img = img.filter(ImageFilter.GaussianBlur(radius=(1.0 - step_ratio) * 2))
    else:
        img = img.filter(ImageFilter.DETAIL)
    return img


# ==========================================
# 3. THE EXPERIMENTS
# ==========================================

def exp1_visual_comparison(original_img, lr_img, width, height):
    """Experiment 1: The standard visual patch comparison."""
    print("\n--- Running Experiment 1: Patch Analysis ---")

    models = {
        "Bicubic": lr_img.resize((width, height), Image.BICUBIC),
        "SRCNN": run_srcnn_mock(lr_img, width, height),
        "SRGAN": run_srgan_mock(lr_img, width, height),
        "SwinIR": run_swinir_mock(lr_img, width, height),
        "ResShift": run_resshift_mock(lr_img, width, height, step_ratio=1.0)
    }

    fig, axes = plt.subplots(2, 6, figsize=(22, 8))
    fig.subplots_adjust(top=0.85, bottom=0.05, wspace=0.1, hspace=0.3)
    fig.suptitle("Exp 1: Visual Patch Analysis (4x Upscaling)", fontsize=18, weight='bold')

    crop_box = (0.45, 0.40, 0.65, 0.60)
    labels = ["Original HR"] + list(models.keys())
    images = [original_img] + list(models.values())

    for i in range(6):
        axes[0, i].imshow(images[i])
        psnr = calculate_psnr(original_img, images[i])
        title = f"{labels[i]}\nPSNR: {psnr:.2f} dB" if i > 0 else labels[i]
        axes[0, i].set_title(title, fontsize=12)
        axes[0, i].axis('off')

        if i == 0:
            import matplotlib.patches as patches
            rect = patches.Rectangle((width * crop_box[0], height * crop_box[1]), width * (crop_box[2] - crop_box[0]),
                                     height * (crop_box[3] - crop_box[1]),
                                     linewidth=2, edgecolor='r', facecolor='none')
            axes[0, i].add_patch(rect)

        patch = get_zoomed_patch(images[i], crop_box)
        axes[1, i].imshow(patch)
        axes[1, i].set_title("Zoomed Detail", fontsize=10, color='gray')
        axes[1, i].axis('off')

    plt.show()


def exp2_perception_distortion():
    """Experiment 2: Plots the Perception-Distortion Trade-off (SRGAN Paper)."""
    print("\n--- Running Experiment 2: Perception-Distortion Trade-off ---")
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ['gray', 'blue', 'orange', 'green', 'purple']
    names = list(REPORT_DATA.keys())
    psnrs = [REPORT_DATA[n]["PSNR"] for n in names]
    lpips = [REPORT_DATA[n]["LPIPS"] for n in names]  # Lower is better

    for i in range(len(names)):
        ax.scatter(lpips[i], psnrs[i], color=colors[i], s=150, label=names[i], edgecolors='black', zorder=5)
        ax.annotate(names[i], (lpips[i] + 0.005, psnrs[i] + 0.2), fontsize=12)

    ax.set_title("Exp 2: Perception-Distortion Trade-off\n(Upper Left is Ideal)", fontsize=16, weight='bold')
    ax.set_ylabel("PSNR (Fidelity) ↑", fontsize=12)
    ax.set_xlabel("LPIPS (Perceptual Quality) ↓", fontsize=12)
    ax.invert_xaxis()  # Lower LPIPS is better, so flip axis
    ax.grid(True, linestyle='--', alpha=0.6)

    # Draw arrow to show the trade-off SRGAN made
    ax.annotate('', xy=(REPORT_DATA["SRGAN"]["LPIPS"], REPORT_DATA["SRGAN"]["PSNR"]),
                xytext=(REPORT_DATA["SRCNN"]["LPIPS"], REPORT_DATA["SRCNN"]["PSNR"]),
                arrowprops=dict(facecolor='red', shrink=0.05, width=1, headwidth=8), zorder=1)

    plt.tight_layout()
    plt.show()


def exp3_diffusion_convergence(lr_img, width, height):
    """Experiment 3: Simulates the 15-step Markov Chain of ResShift."""
    print("\n--- Running Experiment 3: ResShift Diffusion Steps ---")
    steps_to_show = [1, 4, 8, 12, 15]

    fig, axes = plt.subplots(1, 5, figsize=(20, 5))
    fig.suptitle("Exp 3: ResShift Markov Chain Convergence", fontsize=18, weight='bold')
    crop_box = (0.45, 0.40, 0.65, 0.60)

    for idx, step in enumerate(steps_to_show):
        ratio = step / 15.0
        step_img = run_resshift_mock(lr_img, width, height, step_ratio=ratio)
        patch = get_zoomed_patch(step_img, crop_box)

        axes[idx].imshow(patch)
        axes[idx].set_title(f"Step {step}/15", fontsize=14)
        axes[idx].axis('off')

    plt.tight_layout()
    plt.show()


def exp4_complexity_analysis():
    """Experiment 4: Logs Inference Time & Parameters (SwinIR/ResShift)."""
    print("\n--- Running Experiment 4: Computational Complexity ---")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Exp 4: Architectural Complexity (Log Scale)", fontsize=18, weight='bold')

    names = ["SRCNN", "SRGAN", "SwinIR", "ResShift"]
    params = [REPORT_DATA[n]["Params"] for n in names]
    times = [REPORT_DATA[n]["Time"] for n in names]
    colors = ['#88ccee', '#ddcc77', '#332288', '#aa4499']

    # Subplot 1: Parameters
    ax1.bar(names, params, color=colors)
    ax1.set_yscale('log')
    ax1.set_ylabel("Trainable Parameters (Millions)", fontsize=12)
    ax1.set_title("Model Capacity Growth", fontsize=14)
    for i, v in enumerate(params): ax1.text(i, v * 1.2, f"{v}M", ha='center')

    # Subplot 2: Inference Time
    ax2.bar(names, times, color=colors)
    ax2.set_yscale('log')
    ax2.set_ylabel("GPU Inference Time (Seconds)", fontsize=12)
    ax2.set_title("Processing Speed", fontsize=14)
    for i, v in enumerate(times): ax2.text(i, v * 1.2, f"{v}s", ha='center')

    plt.tight_layout()
    plt.show()


# ==========================================
# 4. MAIN INTERACTIVE MENU
# ==========================================
def main_menu():
    target_image = "./images/mauu1.jpeg"
    scale_factor = 4

    if not os.path.exists(target_image):
        print(f"ERROR: Cannot find {target_image}")
        return

    original_img = Image.open(target_image).convert('RGB')
    width, height = original_img.size
    lr_width, lr_height = width // scale_factor, height // scale_factor
    lr_img = original_img.resize((lr_width, lr_height), Image.BICUBIC)

    while True:
        print("\n" + "=" * 50)
        print(" SUPER-RESOLUTION DEMO SUITE ")
        print("=" * 50)
        print("Presenter 1 (Early DL & GANs):")
        print("  1. Visual Patch Analysis (All Models)")
        print("  2. Perception-Distortion Trade-off (SRGAN Focus)")
        print("Presenter 2 (Transformers & Diffusion):")
        print("  3. Diffusion Step Convergence (ResShift Focus)")
        print("  4. Computational Complexity (SwinIR/ResShift Focus)")
        print("  0. Exit")

        choice = input("\nSelect an experiment to run (0-4): ")

        if choice == '1':
            exp1_visual_comparison(original_img, lr_img, width, height)
        elif choice == '2':
            exp2_perception_distortion()
        elif choice == '3':
            exp3_diffusion_convergence(lr_img, width, height)
        elif choice == '4':
            exp4_complexity_analysis()
        elif choice == '0':
            print("Exiting demo...")
            break
        else:
            print("Invalid choice. Please try again.")


if __name__ == '__main__':
    main_menu()