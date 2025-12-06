import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import time

# ==========================================
# CONFIGURATION (Tuned for 12k Resolution)
# ==========================================
BATCH_SIZE = 32768      
EPOCHS = 200            
STEPS_PER_EPOCH = 800   
LR_MAX = 5e-4           
HIDDEN_DIM = 256
NUM_LAYERS = 4
FOURIER_SCALE = 12.0    

# Auto-detect device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
    
print(f"--- Training on {device} (High-Res Mode) ---")

# ==========================================
# MODEL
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
        self.encoder = FourierFeatureMapping(scale=FOURIER_SCALE)
        
        layers = []
        input_dim = 512 
        for _ in range(NUM_LAYERS):
            layers.append(nn.Linear(input_dim, HIDDEN_DIM))
            layers.append(nn.ReLU(inplace=True))
            input_dim = HIDDEN_DIM
        self.backbone = nn.Sequential(*layers)
        
        self.rgb_head = nn.Linear(HIDDEN_DIM, 3)
        self.rgb_act = nn.Sigmoid()
        
        self.density_head = nn.Linear(HIDDEN_DIM, 1)
        self.density_act = nn.Softplus()

    def forward(self, x):
        h = self.backbone(self.encoder(x))
        return torch.cat([self.rgb_act(self.rgb_head(h)), self.density_act(self.density_head(h))], dim=-1)

# ==========================================
# TRAINING LOOP
# ==========================================
def train(volume_path):
    print(f"Loading {volume_path} (Safe Mode)...")
    
    # Mapped loading
    volume_data = np.load(volume_path, mmap_mode='r') 
    
    if len(volume_data.shape) == 3:
        D, H, W = volume_data.shape
        C = 1
    else:
        D, H, W, C = volume_data.shape
        
    print(f"Volume linked: {D}x{H}x{W}, Channels: {C}")

    z_vals = np.linspace(-1, 1, D).astype(np.float32)
    y_vals = np.linspace(-1, 1, H).astype(np.float32)
    x_vals = np.linspace(-1, 1, W).astype(np.float32)
    
    model = NeuralVolume().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR_MAX)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    
    color_loss_fn = nn.MSELoss()
    density_loss_fn = nn.MSELoss() 
    
    print("--- Starting Training ---")
    start_global = time.time()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        density_track = 0.0
        
        for _ in range(STEPS_PER_EPOCH):
            # Sampling
            z_idx = np.random.randint(0, D, BATCH_SIZE)
            y_idx = np.random.randint(0, H, BATCH_SIZE)
            x_idx = np.random.randint(0, W, BATCH_SIZE)
            
            # Fetch Batch
            batch_np = volume_data[z_idx, y_idx, x_idx]
            
            # --- THE FIX IS HERE ---
            target_rgb = torch.from_numpy(batch_np.copy()).float().to(device)
            
            # Smart Normalization: Only divide if the data looks like 0-255 (Uint8)
            # Since your preprocessor saved it as 0.0-1.0, this 'if' will be skipped.
            if target_rgb.max() > 1.0:
                target_rgb = target_rgb / 255.0

            # Prepare Coords
            z_batch = torch.from_numpy(z_vals[z_idx]).unsqueeze(1)
            y_batch = torch.from_numpy(y_vals[y_idx]).unsqueeze(1)
            x_batch = torch.from_numpy(x_vals[x_idx]).unsqueeze(1)
            
            coords = torch.cat([x_batch, y_batch, z_batch], dim=-1).to(device)
            
            optimizer.zero_grad(set_to_none=True)
            
            # Forward
            preds = model(coords)
            pred_rgb = preds[:, :3]      
            pred_density = preds[:, 3:4] 
            
            # Loss Logic
            c_loss = color_loss_fn(pred_rgb, target_rgb)
            
            # Target Density Logic
            pixel_intensity = target_rgb.sum(dim=1, keepdim=True) 
            target_density = (pixel_intensity > 0.05).float()
            
            d_loss = density_loss_fn(pred_density, target_density)
            
            # Combined Loss
            loss = c_loss + 0.1 * d_loss
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            density_track += pred_density.mean().item()

        scheduler.step()
        
        if (epoch+1) % 5 == 0:
            elapsed = time.time() - start_global
            avg_loss = total_loss / STEPS_PER_EPOCH
            avg_dens = density_track / STEPS_PER_EPOCH
            print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.5f} | Avg Dens: {avg_dens:.4f} | Time: {elapsed:.1f}s")
            
        if (epoch+1) % 50 == 0:
            torch.save(model.state_dict(), "tissue_model_final.pth")
            
    torch.save(model.state_dict(), "tissue_model_final.pth")
    print("Model saved.")

if __name__ == "__main__":
    train("processed_data/processed_volume.npy")