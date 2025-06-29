# LineWalker-attack

# 1. Create and Activate a Conda Environment

```bash
conda create -n linewalker python=3.10 -y
conda activate linewalker
```
# 2. Install PyTorch & TorchVision for CUDA 12.4

As of June 2025, the official PyTorch releases may not yet have explicit CUDA 12.4 builds. However, the closest compatible build (CUDA 12.1 or 12.3) generally works if your driver supports it.
Check the official PyTorch Get Started page for updates.
For now, use CUDA 12.1 conda builds (should work on CUDA 12.4 drivers):
```bash
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
```

# 3. Install Other Dependencies

```bash
conda install numpy matplotlib scikit-learn
pip install foolbox
```
