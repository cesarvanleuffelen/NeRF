import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
import time
import os

# --- Configuration ---
# Adjust these based on your GPU memory
BATCH_SIZE = 4096 * 8  # Number of pixels to learn per step
LR = 1e-4              # Learning Rate
EPOCHS = 100           # How many times to cycle through the data
HIDDEN_LAYERS = 3      # Depth of the network
HIDDEN_FEATURES = 256  # Width of the network

# Check for GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if str(device) == 'cpu' and torch.backends.mps.is_available():
    device = torch.device("mps") # Mac M1/M2/M3 Acceleration
print(f"--- Training on {device} ---")

# --- 1. The SIREN Network Architecture ---
class SineLayer(nn.Module):
    """
    A layer that applies a Sine activation function.
    Key for learning high-frequency details in images/volume.
    """
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()
    
    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.linear.in_features, 
                                             1 / self.linear.in_features)      
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.linear.in_features) / self.omega_0, 
                                             np.sqrt(6 / self.linear.in_features) / self.omega_0)
        
    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))

class TissueINR(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Input: (x, y, z) 3 coordinates
        self.net = nn.Sequential(
            SineLayer(3, HIDDEN_FEATURES, is_first=True, omega_0=30),
            SineLayer(HIDDEN_FEATURES, HIDDEN_FEATURES, omega_0=30),
            SineLayer(HIDDEN_FEATURES, HIDDEN_FEATURES, omega_0=30),
            SineLayer(HIDDEN_FEATURES, HIDDEN_FEATURES, omega_0=30),
            # Final Layer: Linear output for RGB (3 channels)
            nn.Linear(HIDDEN_FEATURES, 3) 
        )
        
    def forward(self, coords):
        return self.net(coords)

# --- 2. Data Loader ---
class HistologyVolumeDataset(Dataset):
    def __init__(self, volume_path):
        print(f"Loading data from {volume_path}...")
        self.data = np.load(volume_path) # Shape: (Z_slices, Height, Width, 3)
        
        # Normalize to 0-1 range for training
        if self.data.max() > 1.0:
            self.data = self.data.astype(np.float32) / 255.0
            
        self.D, self.H, self.W, self.C = self.data.shape
        print(f"Volume loaded: {self.D} Slices, {self.H}x{self.W} Resolution")
        
        # We need to map pixels to normalized coordinates (-1 to 1)
        # We don't generate all coordinates upfront (too much RAM).
        # We generate them on the fly in __getitem__ or train loop.

    def __len__(self):
        # Arbitrary large number to keep the epoch loop running
        return 1000

    def sample_batch(self, batch_size):
        """
        Randomly samples 'batch_size' pixels from the volume.
        Returns: 
           coords: (batch_size, 3) -> (x, y, z) normalized -1 to 1
           colors: (batch_size, 3) -> RGB
        """
        # Pick random points in the volume
        z_idx = np.random.randint(0, self.D, batch_size)
        y_idx = np.random.randint(0, self.H, batch_size)
        x_idx = np.random.randint(0, self.W, batch_size)
        
        # Get Ground Truth Colors
        colors = self.data[z_idx, y_idx, x_idx]
        
        # Normalize Coordinates to [-1, 1] range
        # Note: We scale Z independently so the network sees it as a full dimension
        z_norm = (z_idx / (self.D - 1)) * 2 - 1 if self.D > 1 else np.zeros_like(z_idx)
        y_norm = (y_idx / (self.H - 1)) * 2 - 1
        x_norm = (x_idx / (self.W - 1)) * 2 - 1
        
        coords = np.stack([x_norm, y_norm, z_norm], axis=-1).astype(np.float32)
        
        return torch.from_numpy(coords), torch.from_numpy(colors)

# --- 3. Training Function ---
def train(volume_path):
    dataset = HistologyVolumeDataset(volume_path)
    model = TissueINR().to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss() # Compare predicted color vs real color
    
    print("--- Starting Training ---")
    
    for epoch in range(EPOCHS):
        epoch_loss = 0
        steps = 100 # How many batches per epoch
        
        start_time = time.time()
        
        for _ in range(steps):
            # 1. Get Data
            coords, true_colors = dataset.sample_batch(BATCH_SIZE)
            coords, true_colors = coords.to(device), true_colors.to(device)
            
            # 2. Reset Gradients
            optimizer.zero_grad()
            
            # 3. Forward Pass (Ask AI to predict color)
            pred_colors = model(coords)
            
            # 4. Calculate Error
            loss = criterion(pred_colors, true_colors)
            
            # 5. Backpropagate (Learn)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / steps
        elapsed = time.time() - start_time
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.6f} | Time: {elapsed:.2f}s")

        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), "tissue_model.pth")
            print("Model saved -> tissue_model.pth")

if __name__ == "__main__":
    train("processed_data/processed_volume.npy")