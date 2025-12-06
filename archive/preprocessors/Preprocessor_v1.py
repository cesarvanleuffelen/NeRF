import ssl
# 1. Bypass SSL verification
ssl._create_default_https_context = ssl._create_unverified_context

import os
import numpy as np
import cv2
import warnings
import tifffile
from PIL import Image

# 2. Silence Image Size Warnings (Decompression Bombs)
warnings.simplefilter('ignore', Image.DecompressionBombWarning)

from valis import registration 

def preprocess_and_align(
    input_dir, 
    output_dir, 
    target_width=1024
):
    
    # --- Step 1: Setup ---
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"--- Starting Processing for {input_dir} ---")

    # --- Step 2: Initialize VALIS ---
    registrar = registration.Valis(
        src_dir=input_dir,
        dst_dir=output_dir,
        img_list=None, 
        series=0       
    )

    # --- Step 3: Registration (Alignment) ---
    print("1. Running Registration Pipeline...")
    
    # Run the full registration (Rigid + Non-rigid)
    registrar.register()
    
    # --- Step 4: Warping & Downscaling ---
    print(f"2. Warping and Resizing images to width {target_width}px...")
    
    aligned_img_dir = os.path.join(output_dir, "aligned_images")
    
    # --- FIX: Call warp_and_save_slides on the MAIN registrar object ---
    registrar.warp_and_save_slides(
        dst_dir=aligned_img_dir,
        crop="overlap", 
        level=0         
    )
    
    # ... (Keep the top part of your script as is) ...
    
    # Clean up Java memory
    registration.kill_jvm()

    # --- Step 5: Convert to Numpy Stack ---
    print("3. Stacking into 3D Volume...")
    
    # Debug: Check what is actually in the folder
    if not os.path.exists(aligned_img_dir):
        print(f"CRITICAL ERROR: Folder {aligned_img_dir} does not exist.")
        return

    all_files_in_dir = os.listdir(aligned_img_dir)
    print(f"Debug: Found {len(all_files_in_dir)} files in output folder.")
    
    # FILTER: stricter check for images, handling .tiff and .ome.tiff
    valid_extensions = ('.tif', '.tiff', '.png', '.jpg', '.jpeg')
    aligned_files = sorted([
        os.path.join(aligned_img_dir, f) 
        for f in all_files_in_dir
        if f.lower().endswith(valid_extensions) and not f.startswith('.')
    ])
    
    if len(aligned_files) == 0:
        print("ERROR: No aligned images found.")
        print(f"Files present: {all_files_in_dir[:5]}...") # Print first 5 files to help debug
        return

    print(f"Found {len(aligned_files)} images. Loading...")

    volume_stack = []

    for f in aligned_files:
        # Use tifffile for reading as it handles OME-TIFF better than OpenCV sometimes
        try:
            img = tifffile.imread(f)
        except:
            img = cv2.imread(f)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if img is None: 
            print(f"Warning: Could not read {f}")
            continue
            
        # Handle dimensions: tifffile might return (C, H, W) or (H, W, C)
        # We ensure it is (H, W, C)
        if img.ndim == 3 and img.shape[0] < 10: # Likely (Channels, H, W)
             img = np.transpose(img, (1, 2, 0))
        
        # Resize
        h, w = img.shape[:2]
        scale_factor = target_width / w
        new_height = int(h * scale_factor)
        
        img_resized = cv2.resize(img, (target_width, new_height), interpolation=cv2.INTER_AREA)
        
        # Ensure 3 channels (RGB)
        if img_resized.ndim == 2: # Grayscale to RGB
            img_resized = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2RGB)
        elif img_resized.shape[2] == 4: # RGBA to RGB
            img_resized = cv2.cvtColor(img_resized, cv2.COLOR_RGBA2RGB)
            
        volume_stack.append(img_resized)

    # Stack images into (Depth, Height, Width, Channels)
    volume_np = np.stack(volume_stack, axis=0)
    
    save_path = os.path.join(output_dir, "processed_volume.npy")
    np.save(save_path, volume_np)
    
    print(f"--- Done! ---")
    print(f"Volume Shape: {volume_np.shape}")
    print(f"Saved to: {save_path}")
    return volume_np

if __name__ == "__main__":
    # Point this to your actual folder
    preprocess_and_align(
       input_dir='./split1', 
       output_dir='./processed_data', 
       target_width=1500
    )