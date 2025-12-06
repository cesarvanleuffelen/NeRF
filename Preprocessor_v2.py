import os
import cv2
import numpy as np
import imageio.v2 as imageio
from natsort import natsorted
from tqdm import tqdm
from pystackreg import StackReg

# ==========================================
# step functions
# ==========================================

def step_1_downsize(input_dir, output_dir, target_size=(1024, 1024)):
    """
    Resizes images to fit within target_size and centers them on a black canvas.
    Crucial for NeRF so coordinates are consistent.
    """
    # Check if the directory exists, if not, create one
    if not os.path.exists(output_dir): 
        os.makedirs(output_dir)
        
    # Get the images from the directory
    files = natsorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.tif', '.png', '.jpg', '.jpeg'))])
    print(f"--- Step 1: Downsizing {len(files)} images to {target_size} ---")

    # Set the target height & width into seperate variables
    target_w, target_h = target_size

    # Process each image file sequentially to resize and center them
    for f in tqdm(files):
        img_path = os.path.join(input_dir, f) # Construct full file path by joining directory and filename
        
        img = cv2.imread(img_path) # Read images from the path
        if img is None: continue # If no images were found, skip the rest of the function
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Enforce RGB

        h, w = img.shape[:2] # Extract height and width from image dimensions
        scale = min(target_w / w, target_h / h) # Calculate scale factor to fit image within target size while preserving aspect ratio
        new_w, new_h = int(w * scale), int(h * scale) # Compute new dimensions after scaling
        
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA) # Resize image using area interpolation for better quality

        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8) # Create black canvas of target size with 3 color channels
        # Calculate vertical and horizontal offsets to center the resized image on canvas
        y_off = (target_h - new_h) // 2 
        x_off = (target_w - new_w) // 2

        canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized # Place resized image at calculated offset position on canvas
        
        # Save the image to the output directory
        imageio.imwrite(os.path.join(output_dir, f), canvas)

def step_2_align(input_dir, output_dir):
    """
    Uses PyStackReg to rigidly align images (Rotation + Translation).
    """
    # Check if the directory exists, if not, create one
    if not os.path.exists(output_dir): 
        os.makedirs(output_dir)

    # Get the images from the directory    
    files = natsorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.tif', '.png', '.jpg', '.jpeg'))])
    print(f"--- Step 2: Aligning {len(files)} images ---")

    # If no files were found, print error and skip the rest of the function
    if len(files) == 0:
        print("Error: No images found to align.")
        return

    # Align everything to the middle image (usually most stable)
    ref_idx = len(files) // 2 
    print(f"Reference Image Index: {ref_idx} ({files[ref_idx]})")
    
    ref_img = imageio.imread(os.path.join(input_dir, files[ref_idx])) # Load reference image from middle of sequence
    if len(ref_img.shape) == 2: ref_img = np.stack((ref_img,)*3, axis=-1) # Convert grayscale to RGB by stacking channel 3 times
    
    # Convert to grayscale for calculation (StackReg works on 2D matrices)
    ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_RGB2GRAY)
    
    # Initialize Rigid Body (Rotation + Translation, no shearing/warping)
    sr = StackReg(StackReg.RIGID_BODY)

    # Process each image and align it to the reference image
    for f in tqdm(files):
        img = imageio.imread(os.path.join(input_dir, f)) # Load current image from input directory
        if len(img.shape) == 2: img = np.stack((img,)*3, axis=-1) # Convert grayscale to RGB format
        if img.shape[2] == 4: img = img[:,:,:3] # Remove alpha channel if present, keep only RGB channels

        # Calculate Transformation
        img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # Returns the transformation matrix
        t_matrix = sr.register(ref_gray, img_gray)
        
        # Apply Transformation to all 3 Channels
        out_img = np.zeros_like(img)
        for c in range(3):
            # transform() returns float, needs clipping to 0-255
            transformed = sr.transform(img[:,:,c], tmat=t_matrix)
            out_img[:,:,c] = np.clip(transformed, 0, 255)

        # Save
        imageio.imwrite(os.path.join(output_dir, f), out_img.astype(np.uint8))

def step_3_stack_to_npy(input_dir, output_dir):
    """
    Stacks the aligned images into a single .npy file for the NeRF Trainer.
    """
    print("--- Step 3: Stacking into 3D Volume ---")
    
    # Get the images from the directory    
    files = natsorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.tif', '.png', '.jpg', '.jpeg'))])
    
    # If no files were found, print error and skip the rest of the function
    if len(files) == 0:
        print("Error: No aligned images to stack.")
        return

    volume = []
    # Load all images and stack them into a 3D volume array
    for f in tqdm(files):
        img = imageio.imread(os.path.join(input_dir, f)) # Load image from aligned directory
        if len(img.shape) == 2: img = np.stack((img,)*3, axis=-1) # Convert grayscale to RGB if needed
        if img.shape[2] == 4: img = img[:,:,:3] # Remove alpha channel, keep RGB only
        volume.append(img)

    # Stack -> (Depth, Height, Width, 3)
    volume_np = np.stack(volume, axis=0)
    
    # Save volume to output directory
    save_path = os.path.join(output_dir, "processed_volume.npy") 
    np.save(save_path, volume_np)
    
    print(f"--- Done! ---")
    print(f"Volume Shape: {volume_np.shape}")
    print(f"Saved to: {save_path}")

# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    # === CONFIGURATION ===
    RAW_DIR = "./split1"               # Your raw images
    PROCESSED_ROOT = "./processed_data" # Where all steps go
    
    # Folders for intermediate steps
    STEP1_DIR = os.path.join(PROCESSED_ROOT, "step1_resized")
    STEP2_DIR = os.path.join(PROCESSED_ROOT, "step2_aligned")
    
    # Run Pipeline
    # 1. Downsize & Center
    step_1_downsize(RAW_DIR, STEP1_DIR, target_size=(1024, 1024))
    
    # 2. Align (PyStackReg)
    step_2_align(STEP1_DIR, STEP2_DIR)
    
    # 3. Save as .npy for NeRF
    step_3_stack_to_npy(STEP2_DIR, PROCESSED_ROOT)