# GAN Comparison for Super-Resolution

A comprehensive PyTorch project for comparing multiple GAN architectures (SRGAN, WGAN, DCGAN, Basic GAN) on super-resolution tasks using DIV2K and Flickr2K datasets.

## 📋 Project Overview

This project implements and compares 4 different GAN architectures:
- **SRGAN**: Optimized for super-resolution with residual blocks
- **WGAN**: Wasserstein GAN with improved training stability
- **DCGAN**: Deep Convolutional GAN architecture
- **Basic GAN**: Simple feedforward GAN implementation

### Evaluation Metrics

The project evaluates each GAN using:
- **Accuracy**: Classification accuracy of discriminator
- **Fidelity**: Image quality metrics (PSNR, SSIM, L2 distance)
- **Diversity**: Variation score across generated images
- **Confusion Matrix**: Discriminator classification breakdown
- **Generator Loss**: Training loss of generator
- **Discriminator Loss**: Training loss of discriminator
- **Output Images**: Visual comparison for first and last iterations

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create virtual environment (Windows)
python -m venv gan_env
gan_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Datasets

The project uses kagglehub to automatically download datasets:
- DIV2K dataset (sharansmenon/div2k)
- Flickr2K dataset (daehoyang/flickr2k)

### 3. Configure Project

Edit `config.py` to customize settings:
```python
NUM_EPOCHS = 10  # Number of training epochs
BATCH_SIZE = 16  # Batch size
TRAIN_SRGAN = True  # Enable/disable specific models
TRAIN_WGAN = True
TRAIN_DCGAN = True
TRAIN_BASIC_GAN = True
```

### 4. Run Training

```bash
# Quick start with default settings
python quickstart.py

# Or run main script with custom epochs
python main.py --epochs 100 --device cuda
```

## 📁 Project Structure

```
gan-comparison-sr/
├── models/
│   ├── gan_models.py       # All GAN model definitions
│   └── __init__.py
├── data/
│   ├── data_loader.py      # Dataset loaders and utilities
│   └── __init__.py
├── training/
│   ├── trainer.py          # Training loops for each GAN
│   └── __init__.py
├── evaluation/
│   ├── metrics.py          # Evaluation metrics and visualization
│   └── __init__.py
├── utils/
│   ├── helpers.py          # Utility functions
│   └── __init__.py
├── checkpoints/            # Saved model weights
├── outputs/                # Generated results and plots
├── config.py               # Project configuration
├── main.py                 # Main comparison script
├── quickstart.py           # Quick start script
└── requirements.txt        # Project dependencies
```

## 🎯 Key Features

### Model Architectures

**SRGAN Generator**
- 16 residual blocks for feature extraction
- Pixel shuffle upsampling layers
- Content and adversarial losses

**WGAN**
- Wasserstein distance metric
- Weight clipping for stability
- Improved training convergence

**DCGAN**
- Deep convolutional architecture
- Batch normalization throughout
- High-quality image generation

**Basic GAN**
- Fully connected neural networks
- Simple baseline for comparison
- Foundational GAN architecture

### Evaluation System

- **Real-time loss tracking** for generators and discriminators
- **Confusion matrix** analysis of discriminator decisions
- **Image quality metrics** (PSNR, SSIM)
- **Diversity analysis** across batches
- **Frechet distance** calculations
- **Visual comparisons** of generated samples

### Visualization

Generates comprehensive comparison plots:
- Loss curves per model
- Metrics comparison bar charts
- Confusion matrices
- First vs. last iteration samples
- Side-by-side real vs. generated images

## 💾 Output Files

After training, the following files are generated in `outputs/`:
- `comparison_results.json` - Numerical metrics for all models
- `metrics_comparison.png` - Bar charts comparing metrics
- `{model_name}_loss_curves.png` - Training loss visualization
- `{model_name}_first_iteration.png` - Generated samples (first epoch)
- `{model_name}_last_iteration.png` - Generated samples (final epoch)
- `confusion_matrices.png` - Discriminator classification breakdown

Model checkpoints are saved in `checkpoints/`:
- `srgan.pth`
- `wgan.pth`
- `dcgan.pth`
- `basic_gan.pth`

## 📊 Example Results

The project outputs comprehensive comparison metrics:

```
Model Comparison Results:
├── SRGAN
│   ├── Avg Generator Loss: 0.1234
│   ├── Avg Discriminator Loss: 0.5678
│   ├── Avg PSNR: 28.34 dB
│   └── Avg SSIM: 0.8234
├── WGAN
│   ├── Avg Generator Loss: -0.0123
│   ├── Avg Discriminator Loss: 0.0456
│   ├── Avg Diversity: 150.23
│   └── ...
└── [DCGAN and Basic GAN results]
```

## 🔧 Advanced Configuration

### Custom Dataset

To use custom images:
1. Place images in a folder
2. Update data loader to point to your folder
3. Modify image paths in `data/data_loader.py`

### Model Hyperparameters

Edit `config.py` to tune:
- Learning rates for generator/discriminator
- Loss function weights
- Model architecture sizes
- Batch size and epochs

### Loss Functions

SRGAN uses:
- Content Loss (L1): Pixel difference
- Adversarial Loss (BCEWithLogits)
- Perceptual Loss: Optional feature-space loss

## 📚 Dependencies

- PyTorch 2.1.0
- TorchVision 0.16.0
- NumPy 1.24.3
- Pillow 10.0.0
- scikit-image 0.21.0
- scikit-learn 1.3.0
- Matplotlib 3.7.2
- OpenCV 4.8.0.76
- kagglehub 0.2.2

## 🤝 Contributing

Feel free to modify and extend this project for your research or applications.

## 📝 License

This project is open source and available for educational and research purposes.

## 🆘 Troubleshooting

### CUDA Out of Memory
- Reduce `BATCH_SIZE` in `config.py`
- Reduce `HR_SIZE` for smaller images
- Use CPU by setting `DEVICE = "cpu"`

### Dataset Download Issues
- Ensure internet connection
- Check Kaggle API setup for kagglehub
- Verify disk space for datasets

### Slow Training
- Reduce `NUM_WORKERS` in `config.py`
- Use GPU with more VRAM
- Reduce training epochs for testing

## 📖 References

- Ledig, C., et al. "Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network"
- Arjovsky, M., et al. "Wasserstein GAN"
- Radford, A., et al. "Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks"
- Goodfellow, I., et al. "Generative Adversarial Nets"
