import os
import cv2
import numpy as np
from natsort import natsorted
from tqdm import tqdm

def process_images_safe(input_dir, output_dir, target_size=2048):
    if not os.path.exists(output_dir): os.makedirs(output_dir)

    valid_exts = ('.tif', '.png', '.jpg', '.jpeg')
    files = natsorted([f for f in os.listdir(input_dir) if f.lower().endswith(valid_exts)])
    
    if not files: return

    print(f"--- Processing {len(files)} slices (RAM Safe Mode) ---")
    
    # 1. Analyze dimensions first (No loading full images)
    max_h, max_w = 0, 0
    print("Analyzing dimensions...")
    for f in files:
        img_path = os.path.join(input_dir, f)
        # Read only header info if possible to save speed, otherwise fast read
        img = cv2.imread(img_path)
        if img is not None:
            max_h = max(max_h, img.shape[0])
            max_w = max(max_w, img.shape[1])

    final_dim = max(target_size, max_h, max_w)
    print(f"Canvas Resolution: {final_dim}x{final_dim}")

    # 2. Create a memory-mapped file on disk (Zero RAM usage)
    save_path = os.path.join(output_dir, "processed_volume.npy")
    shape = (len(files), final_dim, final_dim, 3)
    
    # Create the file on SSD immediately
    fp = np.lib.format.open_memmap(save_path, mode='w+', dtype=np.float32, shape=shape)

    # 3. Write slice by slice
    for i, f in enumerate(tqdm(files, desc="Writing to Disk")):
        img_path = os.path.join(input_dir, f)
        img = cv2.imread(img_path)
        
        if img is None: continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h, w = img.shape[:2]
        
        # Center logic
        y_off = (final_dim - h) // 2
        x_off = (final_dim - w) // 2
        
        # Create canvas for just this one slice
        canvas = np.zeros((final_dim, final_dim, 3), dtype=np.uint8)
        canvas[y_off:y_off+h, x_off:x_off+w] = img
        
        # Write to disk and flush RAM immediately
        fp[i] = canvas.astype(np.float32) / 255.0
        
        if i % 10 == 0: fp.flush() # Force save to SSD

    fp.flush()
    print(f"--- Done! ---")
    print(f"Saved to: {save_path} (Size: {os.path.getsize(save_path)/1e9:.2f} GB)")

if __name__ == "__main__":
    INPUT_FOLDER = "./split1"
    OUTPUT_FOLDER = "./processed_data"
    process_images_safe(INPUT_FOLDER, OUTPUT_FOLDER, target_size=2048)