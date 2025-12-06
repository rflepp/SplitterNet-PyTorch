# PyTorch SplitterNet

A PyTorch implementation of SplitterNet, a very efficient deep learning model for image denoising optimized for mobile usage. It has shown real time performance on mobile devices (see paper: https://openaccess.thecvf.com/content/CVPR2024/papers/Flepp_Real-World_Mobile_Image_Denoising_Dataset_with_Efficient_Baselines_CVPR_2024_paper.pdf). This implementation is optimized for Apple Silicon (M-series chips) using MPS (Metal Performance Shaders) acceleration, but also supports CUDA and CPU execution.

## Features

- **Apple Silicon Optimization**: Native support for MPS acceleration on macOS.
- **Mixed Precision Training**: Supports Automatic Mixed Precision (AMP) for faster training and lower memory usage.
- **Attention Mechanisms**: Incorporates Channel and Spatial Attention blocks for better feature extraction.
- **TensorBoard Logging**: Tracks loss and PSNR during training.

## Installation

1.  Clone the repository:
    ```bash
    git clone <repository_url>
    cd Pytorch_SplitterNet
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### Training

To train the model, use `train.py`. You need a dataset directory containing paired noisy and clean image patches. Example folder structure and images are given in the repository. Before training, use the data_preprocessing.py script to patches to train the model.

**Basic Usage:**

```bash
python train.py /path/to/dataset 100 16 runs/exp1
```

**Arguments:**

*   `dataset_path`: Path to the dataset directory containing input images.
*   `epochs`: Number of training epochs.
*   `batch_size`: Batch size for training.
*   `save_dir`: Directory to save checkpoints and logs.
*   `--num_filters`: Number of base filters in the model (default: 32).
*   `--val_split`: Fraction of data to use for validation (default: 0.1).
*   `--lr`: Initial learning rate (default: 0.0004).
*   `--num_workers`: Number of data loader workers (default: 8).
*   `--device`: Device to use (auto/mps/cpu/cuda).
*   `--checkpoint`: Path to resume training from a checkpoint.

**Example:**

```bash
python train.py ./data 50 8 ./checkpoints/v1 --lr 0.001 --device mps
```

### Inference

To run the trained model on new images, use `inference.py`.

**Basic Usage:**

```bash
python inference.py checkpoints/v1/checkpoint_best.pt ./input_images ./output_result
```

**Arguments:**

*   `checkpoint`: Path to the trained model checkpoint (`.pt` file).
*   `input_path`: Path to a single image or a directory of images to denoise.
*   `output_dir`: Directory to save the denoised images.
*   `--device`: Device for inference (default: auto-detects cuda/cpu).

## Model Architecture

The SplitterNet architecture is a modify U-Net with a split structure that includes:
- **Downsample Blocks**: Convolution strided layers.
- **Mid Blocks**: Residual blocks with Channel and Spatial Attention.
- **Decoder Blocks**: Transpose convolutions with skip connections.
