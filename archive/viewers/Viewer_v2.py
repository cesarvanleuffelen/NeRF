import torch
import torch.nn as nn
import numpy as np
import pyvista as pv
import sys

# --- Configuration ---
HIDDEN_FEATURES = 256 
MODEL_PATH = "tissue_model.pth"

# Resolution settings
RENDER_WIDTH = 800  
RENDER_HEIGHT = 800
RENDER_DEPTH = 200 # Higher depth = Smoother block

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if str(device) == 'cpu' and torch.backends.mps.is_available():
    device = torch.device("mps")

# --- 1. Re-define the Architecture ---
class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        
    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))

class TissueINR(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            SineLayer(3, HIDDEN_FEATURES, is_first=True, omega_0=30),
            SineLayer(HIDDEN_FEATURES, HIDDEN_FEATURES, omega_0=30),
            SineLayer(HIDDEN_FEATURES, HIDDEN_FEATURES, omega_0=30),
            SineLayer(HIDDEN_FEATURES, HIDDEN_FEATURES, omega_0=30),
            nn.Linear(HIDDEN_FEATURES, 3) 
        )
        
    def forward(self, coords):
        return self.net(coords)

# --- 2. Inference Logic ---
def generate_volume():
    print(f"Loading model from {MODEL_PATH}...")
    model = TissueINR().to(device)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    except FileNotFoundError:
        print("ERROR: tissue_model.pth not found.")
        sys.exit(1)
        
    model.eval()
    
    print(f"Generating Volume ({RENDER_DEPTH}x{RENDER_HEIGHT}x{RENDER_WIDTH})...")

    full_volume = []
    
    # Generate coordinates
    y_coords = np.linspace(-1, 1, RENDER_HEIGHT)
    x_coords = np.linspace(-1, 1, RENDER_WIDTH)
    grid_y, grid_x = np.meshgrid(y_coords, x_coords, indexing='ij')
    xy_flat = np.stack([grid_x.flatten(), grid_y.flatten()], axis=-1)
    xy_tensor = torch.from_numpy(xy_flat).float().to(device)

    # Loop Z
    z_coords = np.linspace(-1, 1, RENDER_DEPTH)
    
    with torch.no_grad():
        for i, z in enumerate(z_coords):
            z_column = torch.full((xy_tensor.shape[0], 1), z, device=device)
            batch_coords = torch.cat([xy_tensor, z_column], dim=-1)
            
            rgb_pred = model(batch_coords)
            
            slice_img = rgb_pred.cpu().numpy().reshape(RENDER_HEIGHT, RENDER_WIDTH, 3)
            full_volume.append(slice_img)
            
            if i % 50 == 0:
                print(f"  Slice {i}/{RENDER_DEPTH}")

    # Stack -> (Depth, Height, Width, 3)
    volume_3d = np.stack(full_volume, axis=0) 
    
    # Clip to 0-1 range
    volume_3d = np.clip(volume_3d, 0, 1)
    return volume_3d

# --- 3. PyVista Volume Viewer ---
if __name__ == "__main__":
    # 1. Generate Data (Values are 0.0 - 1.0 floats)
    vol_data = generate_volume()
    D, H, W, C = vol_data.shape
    
    print(f"Data Shape: {vol_data.shape}")
    print("Calculating transparency (Alpha Channel)...")

    # 2. Add Alpha Channel (Transparency)
    # Convert from Float (0-1) to Uint8 (0-255) for PyVista standard rendering
    vol_uint8 = (vol_data * 255).astype(np.uint8)
    
    # Calculate intensity (Max of RGB) to find where tissue is
    intensity = np.max(vol_uint8, axis=-1)
    
    # Create Opacity Map: Background (dark) is transparent
    opacity = intensity.astype(np.float32) / 255.0
    opacity[opacity < 0.1] = 0.0 # Threshold: anything darker than 10% is invisible
    
    # Combine RGB + Alpha -> RGBA
    data_rgba = np.concatenate(
        [vol_uint8, opacity[..., np.newaxis] * 255],
        axis=-1
    ).astype(np.uint8)

    # 3. Create Grid
    print("Building 3D Grid...")
    # Dimensions (Width, Height, Depth)
    grid = pv.ImageData()
    grid.dimensions = (W, H, D)
    grid.spacing = (1.0, 1.0, 5.0) # Adjust Z-spacing (5.0) to stretch/squash the block

    # 4. Reorder Data for VTK
    # Transpose (D, H, W, C) -> (W, H, D, C) and flatten column-major
    data_reordered = data_rgba.transpose(2, 1, 0, 3)
    data_flat = data_reordered.reshape(-1, 4, order='F')
    
    grid.point_data["colors"] = data_flat

    # 5. Plotting
    print("Opening Window...")
    p = pv.Plotter(window_size=[1000, 800])
    p.set_background("white")

    # Add the Volume with Clipping Widget
    vol = p.add_volume(
        grid,
        scalars="colors",
        shade=True,      # Adds shadows for depth
        diffuse=0.8      # Matte finish
    )
    
    # Add the interactive clipping plane
    try:
        p.add_volume_clip_plane(vol, normal='y', widget_color='black')
    except AttributeError:
        print("Warning: Interactive clipping not supported in this version.")

    p.add_text("Neural Histology Reconstruction", position='upper_left', color='black')

    print("\n=== Controls ===")
    print("- Rotate: Left Click + Drag")
    print("- Zoom: Scroll")
    print("- Cut: Drag the arrow/plane widget to slice inside")
    print("================")

    p.show()