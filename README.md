# Neural Implicit Representation for Histology Tissue Reconstruction

## 1. Introduction

This project implements a Neural Implicit Representation (INR) system for reconstructing 3D volumes from 2D histology tissue slices. Unlike traditional NeRF (Neural Radiance Fields) which models scenes with camera viewpoints, this system learns a continuous 3D representation directly from a stack of aligned tissue images.

The system consists of three main components:

`Preprocessor_v2.py` prepares raw histology images through a three-step pipeline: resizing and centering images to a consistent size, rigid alignment using PyStackReg to correct for misalignment between slices, and stacking the aligned images into a 3D numpy array.

`Trainer_v2.py` trains a SIREN (Sinusoidal Representation Network) neural network that learns to map 3D coordinates (x, y, z) to RGB color values. The network uses periodic sine activations which excel at representing high-frequency details in medical imaging data.

`Viewer_v3.py` generates a complete 3D volume by querying the trained model at regular intervals and visualizes it using PyVista, providing an interactive 3D viewer with volume rendering capabilities.

The end result is a smooth, continuous 3D reconstruction of tissue that can be viewed from any angle, with the ability to generate arbitrary slices and interpolate between the original input images.

## 2. Code Explanation

### Preprocessor_v2.py

The preprocessor handles all data preparation before training. It processes raw histology images through three sequential steps to ensure the data is properly formatted and aligned for the neural network.

#### Step 1: Downsizing and Centering

```python
def step_1_downsize(input_dir, output_dir, target_size=(1024, 1024)):
```

This function resizes all input images to fit within a target size while preserving aspect ratio, then centers them on a black canvas. This is crucial for NeRF training because coordinate normalization requires consistent image dimensions across all slices.

The function reads each image, calculates a scale factor that fits the image within the target dimensions, resizes using area interpolation for quality, and places the resized image on a black canvas at the calculated center position. This ensures that all images have identical dimensions and the tissue is consistently positioned, which is essential for the coordinate-based learning approach.

#### Step 2: Alignment

```python
def step_2_align(input_dir, output_dir):
```

Histology slices often have slight misalignments due to sample preparation, cutting variations, or scanning artifacts. This function uses PyStackReg to perform rigid body alignment (rotation and translation only, no warping) to correct these misalignments.

The alignment process selects the middle image as the reference frame, which is typically the most stable slice in the sequence. For each other image, it calculates a transformation matrix by comparing grayscale versions, then applies this transformation to all three RGB channels separately. The transformed images are saved with the same alignment, creating a coherent 3D volume where corresponding tissue structures align across slices.

#### Step 3: Volume Stacking

```python
def step_3_stack_to_npy(input_dir, output_dir):
```

This final step loads all aligned images and stacks them into a single 3D numpy array with shape (Depth, Height, Width, Channels). The resulting file `processed_volume.npy` contains the complete volume data that the trainer will sample from during training.

The stacking process ensures proper ordering using natural sorting, handles grayscale-to-RGB conversion if needed, and removes alpha channels. The final numpy array is saved in a format that can be efficiently loaded and sampled by the training script.

### Trainer_v2.py

The trainer implements a SIREN-based neural network that learns a continuous 3D function mapping coordinates to colors. SIREN networks use sine activations instead of ReLU, which allows them to represent high-frequency details and smooth interpolations that are essential for medical imaging.

#### Network Architecture

```python
class SineLayer(nn.Module):
```

The SineLayer is the fundamental building block of the SIREN network. It applies a sine activation function to a linear transformation, with a frequency parameter `omega_0` that controls how quickly the function can oscillate. The weight initialization is critical for SIREN networks: the first layer uses a uniform distribution scaled by input features, while hidden layers use a distribution scaled by both input features and the omega_0 parameter. This initialization ensures stable training and prevents vanishing gradients.

```python
class TissueINR(nn.Module):
```

The TissueINR network takes 3D coordinates as input and outputs RGB color values. It consists of an initial SineLayer that expands 3D coordinates to a high-dimensional feature space (512 features), followed by multiple hidden SineLayers that process these features, and a final linear layer that maps to RGB output. The sigmoid activation on the output ensures colors are in the valid [0, 1] range.

#### Data Sampling

```python
class HistologyVolumeDataset(Dataset):
```

The dataset doesn't load all data into memory at once. Instead, it implements a sampling strategy where each training step randomly selects coordinate-color pairs from the volume. This approach allows training on arbitrarily large volumes without memory constraints.

The `sample_batch` method generates random 3D coordinates within the volume bounds, extracts the corresponding RGB values, and normalizes coordinates to the [-1, 1] range. This normalization is essential because SIREN networks work best when inputs are in this range, and it allows the network to learn a consistent coordinate system regardless of the original image dimensions.

#### Training Process

```python
def train(volume_path):
```

The training function initializes the model, optimizer (AdamW with weight decay for regularization), and loss function (L1 loss for sharper results than MSE). Training proceeds in epochs, where each epoch processes multiple batches of randomly sampled coordinate-color pairs.

For each batch, the network predicts colors from coordinates, compares predictions to ground truth using L1 loss, and updates weights through backpropagation. The model is saved periodically as checkpoints and at the end of training. The L1 loss function (mean absolute error) is preferred over L2 (mean squared error) because it produces sharper reconstructions with less blurring in medical imaging applications.

### Viewer_v3.py

The viewer generates a complete 3D volume by querying the trained model at regular intervals and provides interactive visualization using PyVista.

#### Volume Generation

```python
def generate_volume():
```

This function loads the trained model and generates a 3D volume by systematically querying it at all coordinate positions. It creates coordinate grids for X, Y, and Z dimensions, normalizing them to [-1, 1] to match the training coordinate system.

The generation process processes data in chunks to avoid memory overflow when rendering high-resolution volumes. For each Z slice, it creates X-Y coordinate pairs, combines them with the Z coordinate, and queries the model to predict RGB values. The predictions are reshaped into 2D images and stacked to form the complete 3D volume.

#### Visualization

The visualization section converts the generated volume into a format suitable for PyVista's volume rendering. It calculates opacity based on pixel intensity, with an aggressive threshold that sets low-intensity pixels (background) to fully transparent. This creates a clean visualization where only tissue structures are visible.

The volume is loaded into a PyVista ImageData grid with appropriate spacing (wider Z spacing accounts for the physical thickness of histology slices). An interactive 3D viewer is created with volume rendering, shading for depth perception, and an optional clipping plane widget for exploring the interior of the volume.

## 3. How to Run It

### Prerequisites

Install the required Python packages:

```bash
pip install torch torchvision numpy opencv-python imageio natsort tqdm pystackreg pyvista
```

### Step 1: Prepare Your Data

Place your raw histology images in a directory. The images should be named consistently (e.g., `skin_piece_cropped_1.tif`, `skin_piece_cropped_2.tif`, etc.) and should be in a format supported by OpenCV (TIF, PNG, JPG). And create a directory where processed data is saved.

### Step 2: Run the Preprocessor

Edit the configuration section in `Preprocessor_v2.py` to point to your input directory:

```python
RAW_DIR = "./split1"               # Your raw images
PROCESSED_ROOT = "./processed_data" # Where all steps go
```

Then run the preprocessor:

```bash
python Preprocessor_v2.py
```

This will create three outputs:

- `processed_data/step1_resized/` - Resized and centered images
- `processed_data/step2_aligned/` - Aligned images
- `processed_data/processed_volume.npy` - Final 3D volume array

### Step 3: Train the Model

The trainer is configured with high-quality settings by default. You can adjust hyperparameters at the top of `Trainer_v2.py`:

```python
BATCH_SIZE = 8192 * 4   # Increase for faster training if you have GPU memory
LR = 5e-5               # Learning rate
EPOCHS = 500            # Number of training epochs
HIDDEN_LAYERS = 5       # Network depth
HIDDEN_FEATURES = 512   # Network width
```

Run the trainer:

```bash
python Trainer_v2.py
```

Training will save checkpoints every 50 epochs and a final model as `tissue_model.pth`. Monitor the loss values: they should decrease over time. Training time depends on your hardware, but expect several hours for 500 epochs on CPU, or significantly less on GPU.

> During development 3 images with 500 EPOCHS took around 1.25 hours using the tested hardware (look at chapter 4 for details)

### Step 4: Visualize the Results

Before running the viewer, ensure the configuration matches your training settings. In `Viewer_v3.py`, verify:

```python
HIDDEN_FEATURES = 512   # Must match Trainer_v2.py
HIDDEN_LAYERS = 5       # Must match Trainer_v2.py
MODEL_PATH = "tissue_model.pth"
```

You can adjust the rendering resolution:

```python
RENDER_WIDTH = 1500
RENDER_HEIGHT = 1500
RENDER_DEPTH = 200
```

Run the viewer:

```bash
python Viewer_v3.py
```

The viewer will generate the volume (this may take several minutes) and then open an interactive 3D window. You can rotate, zoom, and use the clipping plane to explore the reconstructed tissue volume.

## 4. Tested Hardware

This project has been tested and verified to work on an M1 MacBook. The system configuration includes specific considerations for Apple Silicon architecture.

### System Specifications

The code has been tested on an M1 MacBook with the following characteristics:

- Apple Silicon M1 chip
- 32GB RAM
- macOS Sequoia 15.0.1
- Python 3.11.9

### Performance Considerations

On M1 hardware, training benefits significantly from MPS acceleration compared to CPU-only execution. The viewer also utilizes GPU acceleration when available, making volume generation and rendering much faster.

For optimal performance on M1 MacBooks:

- Ensure you have PyTorch installed with MPS support (PyTorch 1.12+)
- The system will automatically use MPS if available, falling back to CPU if not
- Memory usage is managed through chunking in the viewer, allowing high-resolution rendering even with limited GPU memory

The code is designed to work across different hardware configurations, automatically selecting the best available compute device (CUDA GPU, Apple Silicon GPU, or CPU) without requiring manual configuration.
