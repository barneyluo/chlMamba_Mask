This document details the **Linux-only** environment setup (WSL is supported) for running the chlMamba+Mask R-CNN chloroplast segmentation model, including Conda environment creation, dependency installation (CUDA 12.6), and backbone file configuration.

Example of Chloroplast Segmentation Inference Result
Below is a visual demonstration of the chlMamba+Mask R-CNN model's segmentation performance (inference result sample):

<div align="center">
  <img src="./inference_results_t/vis_000079.jpg" alt="chlMamba+Mask R-CNN Chloroplast Segmentation Result" width="80%">
</div>

## 1. Prerequisites
- **Mandatory**: Linux environment (Ubuntu 20.04/22.04 recommended). If using Windows, set up **Windows Subsystem for Linux (WSL)** first:
  ```bash
  # Enable WSL on Windows (run in PowerShell as Administrator)
  wsl --install
  # Restart your computer, then install Ubuntu from Microsoft Store
  ```
- **CUDA 12.6**: Ensure CUDA 12.6 is installed on your Linux/WSL system (verify with `nvcc --version`).
- **Conda**: Anaconda or Miniconda must be pre-installed (download from [Anaconda Official Site](https://www.anaconda.com/download/success)).

## 2. Create Conda Environment
Create and activate a Conda environment with Python 3.10 (required for dependency compatibility):
```bash
# Create a new Conda environment named "chloroplast-seg" with Python 3.10
conda create -n chloroplast-seg python=3.10 -y

# Activate the environment (critical for all subsequent steps)
conda activate chloroplast-seg
```

## 3. Install Core Dependencies
### 3.1 Install PyTorch (CUDA 12.6)
Install PyTorch 2.6.0 and related libraries compatible with CUDA 12.6:
```bash
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu126
```

### 3.2 Install Detectron2
Install Detectron2 (Facebook Research) via Git clone (recommended for compatibility):
```bash
# Clone the Detectron2 repository
git clone https://github.com/facebookresearch/detectron2.git

# Install Detectron2 in editable mode
python -m pip install -e detectron2

# Alternative: Install directly via Git (if clone fails)
# python -m pip install 'git+https://github.com/facebookresearch/detectron2.git' --user
```

### 3.3 Install Causal Conv1D & Mamba SSM (CUDA 12.6 Compatible)
Download and install the pre-built wheels for `causal_conv1d` and `mamba_ssm` (CUDA 12.6 + Python 3.10 + Linux x86_64):
```bash
# Step 1: Download causal_conv1d wheel (version 1.5.1)
wget https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.5.1/causal_conv1d-1.5.1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

# Step 2: Download mamba_ssm wheel (version 2.2.5)
wget https://github.com/state-spaces/mamba/releases/download/v2.2.5/mamba_ssm-2.2.5+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

# Step 3: Install the downloaded wheels
pip install causal_conv1d-1.5.1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
pip install mamba_ssm-2.2.5+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
```

## 4. Configure chlMamba Backbone Files
After installing Detectron2, add the chlMamba backbone files to the Detectron2 directory:
```bash
# Navigate to the Detectron2 backbone directory (ensure the path matches your clone location)
cd detectron2/detectron2/modeling/backbone/

# Copy your chlMamba backbone files (e.g., chlMamba.py) into this directory
# Replace "/path/to/your/chlMamba_files/" with the actual path to your backbone files
cp /path/to/your/chlMamba_files/* ./

# Return to your project root directory
cd -
```

## 5. Verify Installation
Run the following commands to confirm all dependencies are installed correctly:
```bash
# Verify PyTorch + CUDA
python -c "import torch; print(f'PyTorch Version: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}')"

# Verify Detectron2
python -c "import detectron2; print('Detectron2 Installed Successfully')"

# Verify Mamba SSM
python -c "import mamba_ssm; import causal_conv1d; print('Mamba & Causal Conv1D Installed Successfully')"
```
- **Expected Output**: No errors, and `CUDA Available: True` (if CUDA 12.6 is properly configured).

## 6. Notes
1. **Permission Issues**: If you encounter `Permission denied` errors during installation, add `--user` to the `pip install` commands (e.g., `pip install --user torch==2.6.0 ...`).
2. **WSL Notes**: Ensure CUDA is properly set up in WSL (follow [NVIDIA WSL Guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)).
3. **Wheel Compatibility**: The provided `causal_conv1d` and `mamba_ssm` wheels are only compatible with:
   - Python 3.10
   - Linux x86_64
   - CUDA 12.6
   - PyTorch 2.6.0
4. **Cleanup**: After installation, you can delete the downloaded `.whl` files to save space:
   ```bash
   rm causal_conv1d-1.5.1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
   rm mamba_ssm-2.2.5+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
   ```

## 7. Next Steps
After completing the environment setup:
1. Follow the `chlMamba-Chloroplast-Segmentation-User-Guide.md` to prepare your dataset and run `train.py`.
2. Use `evaluate.py` for inference on trained models.
