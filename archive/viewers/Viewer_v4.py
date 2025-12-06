import torch
import torch.nn as nn
import numpy as np
import pyvista as pv
import sys
import gc

# ==========================================
# CONFIGURATION
# ==========================================
MODEL_PATH = "tissue_model_final.pth"
RENDER_RES = 1024      # Slightly lower res for faster debug
RENDER_DEPTH = 200    
BATCH_SIZE = 131072
DENSITY_BOOST = 5.0   # <--- NEW: Multiplies opacity to make faint tissue visible

device = torch.device("mps")

# ==========================================
# MODEL DEFINITION (Must match Trainer)
# ==========================================
class FourierFeatureMapping(nn.Module):
    def __init__(self, input_dim=3, mapping_size=256, scale=10.0):
        super().__init__()
        self.B = nn.Parameter(torch.randn(input_dim, mapping_size) * scale, requires_grad=False)
        
    def forward(self, x):
        x_proj = (2.0 * np.pi * x) @ self.B
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)

class NeuralVolume(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = FourierFeatureMapping(scale=10.0)
        layers = []
        input_dim = 512
        for _ in range(4):
            layers.append(nn.Linear(input_dim, 256))
            layers.append(nn.ReLU(inplace=True))
            input_dim = 256
        self.backbone = nn.Sequential(*layers)
        self.rgb_head = nn.Linear(256, 3)
        self.rgb_act = nn.Sigmoid()
        self.density_head = nn.Linear(256, 1)
        self.density_act = nn.Softplus()

    def forward(self, x):
        h = self.backbone(self.encoder(x))
        return torch.cat([self.rgb_act(self.rgb_head(h)), self.density_act(self.density_head(h))], dim=-1)

# ==========================================
# GENERATION LOGIC
# ==========================================
def generate_volume():
    print(f"Loading {MODEL_PATH}...")
    if not isinstance(MODEL_PATH, str): # Sanity check
        print("Error: Model path config invalid.")
        sys.exit()
        
    try:
        model = NeuralVolume().to(device)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
    except Exception as e:
        print(f"CRITICAL ERROR LOADING MODEL: {e}")
        print("Ensure 'tissue_model_final.pth' exists and matches the code architecture.")
        sys.exit()

    print(f"Generating Volume {RENDER_RES}x{RENDER_RES}x{RENDER_DEPTH}...")
    
    y_vals = np.linspace(-1, 1, RENDER_RES).astype(np.float32)
    x_vals = np.linspace(-1, 1, RENDER_RES).astype(np.float32)
    z_vals = np.linspace(-1, 1, RENDER_DEPTH).astype(np.float32)
    
    grid_y, grid_x = np.meshgrid(y_vals, x_vals, indexing='ij')
    xy_flat = np.stack([grid_x.flatten(), grid_y.flatten()], axis=-1)
    
    full_volume = []
    
    with torch.no_grad():
        for i, z in enumerate(z_vals):
            if i % 50 == 0: 
                print(f"Rendering slice {i}/{RENDER_DEPTH}...", end="\r")
                gc.collect()
            
            xy_tensor = torch.from_numpy(xy_flat)
            z_val = torch.tensor(z).float()
            
            slice_output = []
            
            # Batch Inference
            for k in range(0, len(xy_tensor), BATCH_SIZE):
                batch_xy = xy_tensor[k : k + BATCH_SIZE].to(device)
                batch_z = z_val.repeat(batch_xy.shape[0], 1).to(device)
                batch_coords = torch.cat([batch_xy, batch_z], dim=-1)
                
                preds = model(batch_coords)
                slice_output.append(preds.cpu().numpy())
            
            slice_flat = np.concatenate(slice_output, axis=0)
            slice_img = slice_flat.reshape(RENDER_RES, RENDER_RES, 4)
            full_volume.append(slice_img)

    print("\nGeneration Complete.")
    return np.stack(full_volume, axis=0)

# ==========================================
# VIEWER
# ==========================================
if __name__ == "__main__":
    # 1. Generate Raw Data
    vol_data = generate_volume()
    
    # 2. Extract & Debug Stats
    rgb = vol_data[..., :3]
    density = vol_data[..., 3]
    
    print("\n--- DATA STATISTICS (DEBUG) ---")
    print(f"Density Min: {density.min():.4f}")
    print(f"Density Max: {density.max():.4f}")
    print(f"Density Mean: {density.mean():.4f}")
    print(f"RGB Mean: {rgb.mean():.4f}")
    
    if density.max() < 0.01:
        print("\nWARNING: Model output is near zero.")
        print("Possible causes:")
        print("1. Training didn't run long enough.")
        print("2. The 'processed_volume.npy' was empty/black.")
        print("3. Learning rate was too high (model collapsed).")
    
    print("\nProcessing Opacity...")

    # 3. APPLY BOOST (Make faint stuff visible)
    density = density * DENSITY_BOOST
    
    # 4. SOFT Thresholding (Instead of Hard Cutoff)
    # Only cut truly empty space (noise), keep faint tissue
    density[density < 0.05] = 0.0
    density = np.clip(density, 0.0, 1.0)
    
    # Re-check stats after boost
    print(f"Boosted Max Density: {density.max():.4f}")

    # 5. Convert to RGBA
    vol_uint8 = (rgb * 255).astype(np.uint8)
    alpha_uint8 = (density * 255).astype(np.uint8)
    rgba = np.concatenate([vol_uint8, alpha_uint8[..., np.newaxis]], axis=-1)
    
    # Cleanup
    del vol_data, rgb, density, vol_uint8, alpha_uint8
    gc.collect()

    # 6. PyVista Visualization
    print("Initializing PyVista...")
    D, H, W, _ = rgba.shape
    grid = pv.ImageData()
    grid.dimensions = (W, H, D)
    grid.spacing = (1.0, 1.0, 5.0)
    
    data_reordered = rgba.transpose(2, 1, 0, 3)
    grid.point_data["colors"] = data_reordered.reshape(-1, 4, order='F')
    
    del rgba, data_reordered
    gc.collect()

    pl = pv.Plotter(window_size=[1200, 900])
    
    # Changed background to Dark Gray to see if "Black" tissue is being rendered
    pl.set_background('#222222') 
    
    vol = pl.add_volume(
        grid, 
        scalars="colors", 
        opacity="linear",
        shade=True,
        diffuse=0.9
    )
    
    pl.add_volume_clip_plane(vol, normal='x', widget_color='white')
    pl.add_text(f"Debug Mode | Boost: {DENSITY_BOOST}x", font_size=12, color='white')
    
    print("Opening Window...")
    pl.show()