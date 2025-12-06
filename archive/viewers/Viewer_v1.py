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
RENDER_DEPTH = 200 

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

    volume_3d = np.stack(full_volume, axis=0) 
    volume_3d = np.clip(volume_3d, 0, 1)
    return volume_3d

# --- 3. PyVista Viewer (Corrected) ---
if __name__ == "__main__":
    # 1. Get Data -> Shape is (Depth, Height, Width, 3)
    vol_data = generate_volume()
    D, H, W, C = vol_data.shape
    
    print(f"Data Shape: {vol_data.shape}")
    print("Converting to PyVista Grid...")

    # 2. Create the Grid
    # PyVista expects dimensions in (X, Y, Z) order -> (Width, Height, Depth)
    grid = pv.ImageData()
    grid.dimensions = (W, H, D)
    
    # Set the spacing (The physical distance between points)
    # (x_res, y_res, z_res)
    # We set Z to 5.0 to represent the gaps we filled in
    grid.spacing = (1.0, 1.0, 5.0) 
    
    # 3. The Crucial Fix: Reordering Data
    # We transpose from (D, H, W, C) -> (W, H, D, C) to match (X, Y, Z)
    data_reordered = vol_data.transpose(2, 1, 0, 3)
    
    # We flatten using order='F' (Fortran-style / Column-major)
    # This is required because VTK (the engine behind PyVista) is old-school C++ 
    # and reads memory differently than Python.
    data_flat = data_reordered.reshape(-1, 3, order='F')
    
    grid.point_data["colors"] = data_flat

    # 4. Visualization
    print("Opening PyVista Plotter...")
    pl = pv.Plotter()
    pl.add_text("Neural Histology Reconstruction", font_size=16)

    # Add the orthogonal slicing widget
    pl.add_mesh_slice_orthogonal(
        grid, 
        scalars="colors", 
        rgb=True
    )
    
    pl.show_axes()
    pl.show_grid()
    
    print("\n--- CONTROLS ---")
    print(" - Drag the crosshair/planes to slice.")
    print(" - Left click & drag to rotate.")
    pl.show()