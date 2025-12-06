import torch
import torch.nn as nn
import numpy as np
import pyvista as pv
import sys

# Configuration
HIDDEN_FEATURES = 512 # Number of neurons in each hidden layer (match trainer config)
HIDDEN_LAYERS = 5 # Number of intermediate network layers (match trainer config)
MODEL_PATH = "tissue_model.pth" # Path from script to model

RENDER_WIDTH = 1500  # Render width of each slice
RENDER_HEIGHT = 1500 # Render height of each slice
RENDER_DEPTH = 200 # Render depth of the volume

# Select best available compute device: CUDA GPU, Apple Silicon GPU, or CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if str(device) == 'cpu' and torch.backends.mps.is_available():
    device = torch.device("mps")

# Re-define the Architecture
class SineLayer(nn.Module):
    # Initialize sine activation layer: in_features/out_features define layer size, omega_0 controls frequency, is_first marks first layer
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        
    # Apply sine activation to linear transformation output
    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))

# Neural network that maps 3D coordinates to RGB color values, architecture must match training
class TissueINR(nn.Module):
    # Build network architecture with sine activation layers matching training configuration
    def __init__(self):
        super().__init__()
        layers = []
        layers.append(SineLayer(3, HIDDEN_FEATURES, is_first=True, omega_0=30)) # First layer takes 3D coordinates
        # Add specified number of hidden layers with same feature size
        for _ in range(HIDDEN_LAYERS):
            layers.append(SineLayer(HIDDEN_FEATURES, HIDDEN_FEATURES, omega_0=30))
            
        self.net = nn.Sequential(*layers) # Chain all layers into sequential network
        self.final_linear = nn.Linear(HIDDEN_FEATURES, 3) # Final layer outputs RGB values (3 channels)
        self.sigmoid = nn.Sigmoid()  # Constrains output to valid color range [0,1]
        
    # Forward pass: input coordinates, output predicted RGB color
    def forward(self, coords):
        x = self.net(coords)
        return self.sigmoid(self.final_linear(x)) # Apply sigmoid to ensure valid color range

# Inference Logic
def generate_volume():
    print(f"Loading model from {MODEL_PATH}...")
    model = TissueINR().to(device) # Create model instance and move to compute device
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device)) # Load trained weights from saved checkpoint
    except Exception as e:
        print(f"ERROR: Could not load model. {e}")
        print("Did you retrain using the NEW Trainer.py?")
        sys.exit(1)
        
    model.eval() # Set model to evaluation mode, disables dropout and batch normalization updates
    
    print(f"Generating Volume ({RENDER_DEPTH}x{RENDER_HEIGHT}x{RENDER_WIDTH})...")

    full_volume = []
    
    y_coords = np.linspace(-1, 1, RENDER_HEIGHT) # Generate normalized Y coordinates from -1 to 1
    x_coords = np.linspace(-1, 1, RENDER_WIDTH) # Generate normalized X coordinates from -1 to 1
    grid_y, grid_x = np.meshgrid(y_coords, x_coords, indexing='ij') # Create 2D coordinate grids for each pixel
    xy_flat = np.stack([grid_x.flatten(), grid_y.flatten()], axis=-1) # Flatten grids into array of (x,y) pairs
    
    # Process in chunks to avoid memory overflow with 1500px
    chunk_size = 800000 
    
    z_coords = np.linspace(-1, 1, RENDER_DEPTH) # Generate normalized Z coordinates for each slice
    
    # Disable gradient computation during inference to save memory and speed
    with torch.no_grad():
        # Generate each slice of the volume sequentially
        for i, z in enumerate(z_coords):
            # Create full slice coordinates
            xy_tensor = torch.from_numpy(xy_flat).float() # Convert coordinate array to PyTorch tensor
            
            slice_pixels = []
            
            # Chunking loop for the slice
            for k in range(0, len(xy_tensor), chunk_size):
                batch_xy = xy_tensor[k : k + chunk_size].to(device) # Move coordinate batch to device
                z_column = torch.full((batch_xy.shape[0], 1), z, device=device) # Create Z coordinate column with same value
                batch_coords = torch.cat([batch_xy, z_column], dim=-1) # Combine X,Y,Z into 3D coordinates
                
                rgb_pred = model(batch_coords) # Predict RGB colors for coordinate batch
                slice_pixels.append(rgb_pred.cpu().numpy()) # Move predictions to CPU and convert to numpy
            
            slice_flat = np.concatenate(slice_pixels, axis=0) # Combine all chunks into single slice array
            slice_img = slice_flat.reshape(RENDER_HEIGHT, RENDER_WIDTH, 3) # Reshape flat array into 2D image with RGB
            full_volume.append(slice_img) # Add completed slice to volume list
            
            # Print progress every 20 slices to track generation
            if i % 20 == 0:
                print(f"  Slice {i}/{RENDER_DEPTH}")

    volume_3d = np.stack(full_volume, axis=0) # Stack all slices along depth axis to create 3D volume
    return volume_3d

# PyVista Volume Viewer
if __name__ == "__main__":
    vol_data = generate_volume() # Generate 3D volume by querying trained model at all coordinates
    D, H, W, C = vol_data.shape # Extract dimensions: depth, height, width, channels
    
    print(f"Data Shape: {vol_data.shape}")
    print("Calculating transparency...")

    vol_uint8 = (vol_data * 255).astype(np.uint8) # Convert normalized [0,1] values to 8-bit integers [0,255]
    
    # Calculate intensity for opacity
    intensity = np.max(vol_uint8, axis=-1)
    opacity = intensity.astype(np.float32) / 255.0
    
    # Aggressive cleanup of background
    # Since we use Sigmoid, background should be very close to 0 (e.g., 0.01)
    opacity[opacity < 0.15] = 0.0 
    
    # Combine RGB channels with opacity channel to create RGBA volume for rendering
    data_rgba = np.concatenate(
        [vol_uint8, opacity[..., np.newaxis] * 255],
        axis=-1
    ).astype(np.uint8) 

    print("Building 3D Grid...")
    grid = pv.ImageData() # Create PyVista image data structure for volume rendering
    grid.dimensions = (W, H, D) # Set grid dimensions matching volume size
    grid.spacing = (1.0, 1.0, 1.0) # Set voxel spacing: wider Z spacing accounts for slice thickness

    data_reordered = data_rgba.transpose(2, 1, 0, 3) # Reorder axes from (D,H,W,C) to (W,H,D,C) for PyVista
    data_flat = data_reordered.reshape(-1, 4, order='F') # Flatten to 1D array of RGBA values using Fortran order
    grid.point_data["colors"] = data_flat # Assign color data to grid points for volume rendering

    print("Opening Window...")
    p = pv.Plotter(window_size=[1000, 800]) # Create visualization window with specified dimensions
    p.set_background("white")

    # Add volume to plotter with shading enabled for realistic 3D appearance
    vol = p.add_volume(
        grid,
        scalars="colors",
        shade=True,      # Enable lighting calculations for depth perception
        diffuse=0.8      # Set diffuse reflection coefficient for material appearance
    )
    
    # Attempt to add interactive clipping plane widget, skip if not supported by PyVista version
    try:
        p.add_volume_clip_plane(vol, normal='y', widget_color='black')
    except AttributeError:
        pass

    p.add_text("High-Res Neural Reconstruction", position='upper_left', color='black')
    p.show()