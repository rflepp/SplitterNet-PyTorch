"""Evaluation script for PyTorch SplitterNet.

Calculates PSNR and SSIM metrics for the model on a test dataset.
"""

import argparse
import logging
import math
import os
import sys
from glob import glob
from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from data import _load_image, _collect_and_pair_images
from inference import load_model, denoise_image

def calculate_psnr(img1: Tensor, img2: Tensor) -> float:
    """Calculates PSNR between two images.
    
    Args:
        img1: First image tensor (0-1 range).
        img2: Second image tensor (0-1 range).
        
    Returns:
        PSNR value.
    """
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * torch.log10(1.0 / mse).item()

def gaussian_window(window_size: int, sigma: float, channel: int) -> Tensor:
    """Generates a Gaussian window for SSIM calculation."""
    _1D_window = torch.tensor([
        math.exp(-(x - window_size // 2)**2 / float(2 * sigma**2))
        for x in range(window_size)
    ])
    _1D_window = _1D_window / _1D_window.sum()
    _1D_window = _1D_window.unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window

def calculate_ssim(
    img1: Tensor, 
    img2: Tensor, 
    window_size: int = 11, 
    window_sigma: float = 1.5, 
    size_average: bool = True
) -> float:
    """Calculates SSIM between two images using 11x11 Gaussian window.
    
    Matches TF implementation parameters:
    filter_size=11, filter_sigma=1.5, k1=0.01, k2=0.03
    """
    channel = img1.size(0)
    window = gaussian_window(window_size, window_sigma, channel).to(img1.device, dtype=img1.dtype)
    
    mu1 = F.conv2d(img1.unsqueeze(0), window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2.unsqueeze(0), window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1.unsqueeze(0) * img1.unsqueeze(0), window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2.unsqueeze(0) * img2.unsqueeze(0), window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1.unsqueeze(0) * img2.unsqueeze(0), window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean().item()
    return ssim_map.mean(1).mean(1).mean(1).item()

def evaluate(checkpoint_path: str, dataset_path: str, device: str):
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # Load Model
    logging.info(f"Loading model from {checkpoint_path} on {device}")
    try:
        model = load_model(checkpoint_path, device)
    except FileNotFoundError:
        logging.error(f"Checkpoint not found at {checkpoint_path}")
        return

    # Prepare Dataset
    # Using existing logic for cleaner path handling
    original_images_path = os.path.join(dataset_path, "original") # Assuming standard structure or adapting
    denoised_images_path = os.path.join(dataset_path, "denoised") # Assuming standard structure or adapting
    
    # Check if direct subdirs exist, if not assume the path itself might be the container 
    # (though data.py expects /original_patches etc. usually, let's see)
    # Actually, looking at data.py: _collect_and_pair_images takes root paths to 'original' and 'denoised' folders
    # The user request implies "as in the old repo", which iterated over subdirs OR flattened lists.
    # Let's try to be smart about finding the images.
    
    # We'll use the robust _collect_and_pair_images from data.py
    # But wait, data.py _collect_and_pair_images logic is a bit specific to 'original_patches' subfolders.
    # Let's try to pass the exact paths if they exist, or let it fallback.
    
    # If the user passes a root dir like 'samsung_s22_ultra' it likely has 'original' and 'denoised' inside.
    if os.path.isdir(os.path.join(dataset_path, "original")) and os.path.isdir(os.path.join(dataset_path, "denoised")):
        original_base = os.path.join(dataset_path, "original")
        denoised_base = os.path.join(dataset_path, "denoised")
    else:
        # Fallback: maybe the user passed explicit separate dirs? No, arg is 'dataset_path'.
        # Assume flattened structure inside the passed dir if standard subdirs don't exist?
        # Or maybe the passed dir IS the collection of subdirs (like test_set/ directory layer).
        original_base = dataset_path 
        denoised_base = dataset_path # This is risky with the current data.py logic.
        
        # Let's assume standard structure: dataset_path/original and dataset_path/denoised
        # If not, we might need to adjust.
        # But for now, let's stick to the most likely structure found in the other repo (samsung_s22_ultra has original/denoised)
        pass

    logging.info(f"Scanning for images in {dataset_path}...")
    
    noisy_files: List[str] = []
    clean_files: List[str] = []

    # Method 1: Try using data.py's logic (good for patch-based datasets)
    try:
        p_orig = os.path.join(dataset_path, "original")
        p_denoised = os.path.join(dataset_path, "denoised")
        if not os.path.exists(p_orig): p_orig = dataset_path
        if not os.path.exists(p_denoised): p_denoised = dataset_path
        
        noisy_files, clean_files = _collect_and_pair_images(p_orig, p_denoised)
    except Exception as e:
        logging.debug(f"data._collect_and_pair_images failed or found nothing: {e}")

    # Method 2: Simple folder matching (Fall back if Method 1 found nothing)
    if not noisy_files:
        logging.info("Using simple folder matching...")
        # Check for direct 'original' and 'denoised' subdirectories
        orig_dir = os.path.join(dataset_path, "original")
        denoised_dir = os.path.join(dataset_path, "denoised")
        
        if os.path.isdir(orig_dir) and os.path.isdir(denoised_dir):
            # Simple 1:1 matching by filename
            n_files = sorted(glob(os.path.join(orig_dir, "*")))
            c_files = sorted(glob(os.path.join(denoised_dir, "*")))
            
            # Simple matching strategy: same filenames
            # Create dict for faster matching
            c_dict = {os.path.basename(f): f for f in c_files}
            
            for n_f in n_files:
                basename = os.path.basename(n_f)
                if basename in c_dict:
                    noisy_files.append(n_f)
                    clean_files.append(c_dict[basename])
        
        elif os.path.isdir(os.path.join(dataset_path, "test_set", "original")):
             # Old repo structure
             orig_dir = os.path.join(dataset_path, "test_set", "original")
             denoised_dir = os.path.join(dataset_path, "test_set", "denoised")
             n_files = sorted(glob(os.path.join(orig_dir, "*")))
             c_files = sorted(glob(os.path.join(denoised_dir, "*")))
             
             c_dict = {os.path.basename(f): f for f in c_files}
             for n_f in n_files:
                basename = os.path.basename(n_f)
                if basename in c_dict:
                    noisy_files.append(n_f)
                    clean_files.append(c_dict[basename])


    if not noisy_files:
        logging.error("No image pairs found.")
        return

    logging.info(f"Found {len(noisy_files)} pairs. Starting evaluation...")
    
    psnr_noisy_list = []
    psnr_denoised_list = []
    ssim_noisy_list = []
    ssim_denoised_list = []
    
    for i, (noisy_path, clean_path) in enumerate(zip(noisy_files, clean_files)):
        try:
            # Load GT
            clean_tensor = _load_image(clean_path).to(device)
            # Load Noisy
            noisy_tensor = _load_image(noisy_path).to(device)
            
            # Predict
            with torch.no_grad():
                # Pad to multiple of 32
                h, w = noisy_tensor.shape[1], noisy_tensor.shape[2]
                pad_h = (32 - h % 32) % 32
                pad_w = (32 - w % 32) % 32
                
                input_tensor = F.pad(noisy_tensor.unsqueeze(0), (0, pad_w, 0, pad_h), mode='reflect')
                
                denoised_tensor = model(input_tensor).squeeze(0)
                
                # Crop back to original size
                denoised_tensor = denoised_tensor[:, :h, :w]
                
                # Clamp to 0-1
                denoised_tensor = torch.clamp(denoised_tensor, 0.0, 1.0)
            
            # Metrics
            psnr_noisy = calculate_psnr(clean_tensor, noisy_tensor)
            psnr_denoised = calculate_psnr(clean_tensor, denoised_tensor)
            
            ssim_noisy = calculate_ssim(clean_tensor, noisy_tensor)
            ssim_denoised = calculate_ssim(clean_tensor, denoised_tensor)
            
            # Store
            psnr_noisy_list.append(psnr_noisy)
            psnr_denoised_list.append(psnr_denoised)
            ssim_noisy_list.append(ssim_noisy)
            ssim_denoised_list.append(ssim_denoised)
            
            # Use carriage return to overwite line for progress bar effect
            sys.stdout.write(f"\rProcessed {i+1}/{len(noisy_files)} | PSNR_D: {psnr_denoised:.2f} | SSIM_D: {ssim_denoised:.4f}")
            sys.stdout.flush()
            
        except Exception as e:
            logging.warning(f"\nError processing pair {noisy_path} and {clean_path}: {e}")
            continue

    print() # Newline after loop
    
    # Calculate Averages
    avg_psnr_noisy = sum(psnr_noisy_list) / len(psnr_noisy_list) if psnr_noisy_list else 0
    avg_psnr_denoised = sum(psnr_denoised_list) / len(psnr_denoised_list) if psnr_denoised_list else 0
    avg_ssim_noisy = sum(ssim_noisy_list) / len(ssim_noisy_list) if ssim_noisy_list else 0
    avg_ssim_denoised = sum(ssim_denoised_list) / len(ssim_denoised_list) if ssim_denoised_list else 0
    
    logging.info("-" * 40)
    logging.info(f"Evaluation Results ({len(noisy_files)} images):")
    logging.info("-" * 40)
    logging.info(f"Avg PSNR (Noisy):    {avg_psnr_noisy:.4f}")
    logging.info(f"Avg PSNR (Denoised): {avg_psnr_denoised:.4f}")
    logging.info(f"Avg SSIM (Noisy):    {avg_ssim_noisy:.4f}")
    logging.info(f"Avg SSIM (Denoised): {avg_ssim_denoised:.4f}")
    logging.info("-" * 40)
    
    return avg_psnr_denoised, avg_ssim_denoised

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate PyTorch SplitterNet")
    parser.add_argument("checkpoint", help="Path to model checkpoint")
    parser.add_argument("dataset_path", help="Path to dataset directory (contains 'original' and 'denoised' structures)")
    parser.add_argument("--device", default="auto", help="Device to run on (cuda, mps, cpu, auto)")
    
    args = parser.parse_args()
    
    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
            
    evaluate(args.checkpoint, args.dataset_path, device)
