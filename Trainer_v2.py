import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
import time
import os

# --- Configuration (High Quality) ---
BATCH_SIZE = 8192 * 4   # Number of coordinate-color pairs processed together per training step
LR = 5e-5               # Learning rate controls how much model weights update per gradient step
EPOCHS = 500            # Total number of complete passes through the training data
HIDDEN_LAYERS = 5       # Number of intermediate neural network layers between input and output
HIDDEN_FEATURES = 512   # Number of neurons in each hidden layer, determines model capacity

# Select best available compute device: CUDA GPU, Apple Silicon GPU, or CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if str(device) == 'cpu' and torch.backends.mps.is_available():
    device = torch.device("mps")
print(f"--- Training on {device} ---")

# SIREN network
class SineLayer(nn.Module):
    # Initialize sine activation layer: in_features/out_features define layer size, omega_0 controls frequency, is_first marks first layer
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()
    
    # Initialize layer weights with SIREN-specific distributions for stable training
    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.linear.in_features, 
                                             1 / self.linear.in_features)  # First layer uses uniform distribution scaled by input size     
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.linear.in_features) / self.omega_0, 
                                             np.sqrt(6 / self.linear.in_features) / self.omega_0) # Hidden layers use scaled uniform distribution based on omega_0

    # Apply sine activation to linear transformation output
    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))

# Neural network that maps 3D coordinates to RGB color values using SIREN architecture
class TissueINR(nn.Module):
    # Build network architecture with sine activation layers
    def __init__(self):
        super().__init__()
        
        layers = []
        # First layer takes 3D coordinates (x,y,z) and outputs hidden features
        layers.append(SineLayer(3, HIDDEN_FEATURES, is_first=True, omega_0=30))
        
        # Add specified number of hidden layers with same feature size
        for _ in range(HIDDEN_LAYERS):
            layers.append(SineLayer(HIDDEN_FEATURES, HIDDEN_FEATURES, omega_0=30))
            
        # Output Layer
        self.net = nn.Sequential(*layers) # Chain all layers into sequential network
        self.final_linear = nn.Linear(HIDDEN_FEATURES, 3) # Final layer outputs RGB values (3 channels)
        self.sigmoid = nn.Sigmoid() # Forces output to 0.0 - 1.0
        
    # Forward pass: input coordinates, output predicted RGB color
    def forward(self, coords):
        x = self.net(coords)
        return self.sigmoid(self.final_linear(x)) # Apply sigmoid to ensure valid color range [0,1]

# Data Loader
class HistologyVolumeDataset(Dataset):
    def __init__(self, volume_path):
        print(f"Loading data from {volume_path}...")
        self.data = np.load(volume_path) # Load 3D volume array from saved numpy file
        
        # Ensure 0-1 float range
        if self.data.max() > 1.0:
            self.data = self.data.astype(np.float32) / 255.0
            
        self.D, self.H, self.W, self.C = self.data.shape
        print(f"Volume loaded: {self.D} Slices, {self.H}x{self.W}")

    # Return number of training steps per epoch (not actual dataset size)
    def __len__(self):
        return 1000 # Steps per epoch

    # Randomly sample batch of coordinate-color pairs from volume
    def sample_batch(self, batch_size):
        # Pick random points
        z_idx = np.random.randint(0, self.D, batch_size)
        y_idx = np.random.randint(0, self.H, batch_size)
        x_idx = np.random.randint(0, self.W, batch_size)
        
        colors = self.data[z_idx, y_idx, x_idx] # Extract RGB colors at randomly sampled 3D positions
        
        # Normalize Coords (-1 to 1)
        # Use single precision for Z to avoid floating point errors in thin slices
        z_norm = (z_idx / (self.D - 1)) * 2 - 1 if self.D > 1 else np.zeros_like(z_idx)
        y_norm = (y_idx / (self.H - 1)) * 2 - 1
        x_norm = (x_idx / (self.W - 1)) * 2 - 1
        
        coords = np.stack([x_norm, y_norm, z_norm], axis=-1).astype(np.float32) # Combine normalized coordinates into array
        return torch.from_numpy(coords), torch.from_numpy(colors) # Convert numpy arrays to PyTorch tensors

#  Training Function
def train(volume_path):
    dataset = HistologyVolumeDataset(volume_path) # Initialize dataset with volume data
    model = TissueINR().to(device) # Create model and move to GPU/CPU device
    
    # Use AdamW for better weight decay (helps reduce noise in empty space)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    
    # L1 Loss measures mean absolute error between predicted and true colors, produces sharper results than mean squared error
    criterion = nn.L1Loss() 
    
    print("--- Starting High-Res Training ---")
    
    # Train model for specified number of epochs
    for epoch in range(EPOCHS):
        epoch_loss = 0
        steps = 50 # batches per epoch
        
        start_time = time.time() # Record start time to measure epoch duration
        
        # Process multiple batches per epoch
        for _ in range(steps):
            coords, true_colors = dataset.sample_batch(BATCH_SIZE) # Sample random coordinate-color pairs
            coords, true_colors = coords.to(device), true_colors.to(device) # Move data to compute device
            
            optimizer.zero_grad() # Clear previous gradient calculations
            pred_colors = model(coords) # Forward pass: predict colors from coordinates
            loss = criterion(pred_colors, true_colors) # Calculate error between predictions and ground truth
            loss.backward() # Compute gradients via backpropagation
            optimizer.step() # Update model weights using computed gradients
            
            epoch_loss += loss.item() # Accumulate loss value for averaging
            
        avg_loss = epoch_loss / steps # Calculate average loss across all batches
        elapsed = time.time() - start_time # Compute time taken for this epoch
        
        # Print progress less frequently to reduce clutter
        if epoch % 5 == 0:
            print(f"Epoch {epoch}/{EPOCHS} | Loss: {avg_loss:.6f} | Time: {elapsed:.2f}s")

        # Save model occasionally
        if (epoch + 1) % 50 == 0:
            torch.save(model.state_dict(), "tissue_model.pth") # Save model weights to file for checkpoint recovery
            print(f"Saved Checkpoint at Epoch {epoch+1}")

    torch.save(model.state_dict(), "tissue_model.pth") # Save final trained model weights
    print("Final Model Saved -> tissue_model.pth")

if __name__ == "__main__":
    train("processed_data/processed_volume.npy")