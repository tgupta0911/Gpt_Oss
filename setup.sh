#!/bin/bash

# Check Python version
python_version=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo "Current Python version: $python_version"

if [ "$python_version" == "3.12" ]; then
    echo "Python 3.12 detected. Installing Miniconda..."
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
    bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3
    source ~/miniconda3/etc/profile.d/conda.sh
else
    echo "Python 3.12 not detected. Assuming Conda is already set up or skipping Miniconda install."
    # We still need to source conda to make sure it's available
    source ~/miniconda3/etc/profile.d/conda.sh || true
fi

# Set Conda configurations
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r || true

# Create and activate the conda environment
echo "Creating conda environment 'train_final' with Python 3.10..."
conda create -n train_final python=3.10 -y
conda activate train_final

# Upgrade pip, setuptools, wheel
echo "Upgrading pip, setuptools, and wheel..."
pip install --upgrade pip setuptools wheel

# Install dependencies from requirements.txt
echo "Installing pip dependencies..."
pip install -r requirements.txt

# Verify installation
echo "Verifying installed packages..."
pip list | grep -E "torch|transformers|trl|unsloth|xformers|mergekit|weave"
