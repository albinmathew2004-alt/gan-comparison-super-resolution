"""
GETTING STARTED GUIDE - GAN COMPARISON PROJECT

This guide will help you set up and run the project.
"""

# ============================================================================
# STEP 1: INSTALL DEPENDENCIES
# ============================================================================

# On Windows PowerShell:
# python -m venv gan_env
# gan_env\Scripts\Activate.ps1
# pip install -r requirements.txt

# On Windows Command Prompt:
# python -m venv gan_env
# gan_env\Scripts\activate
# pip install -r requirements.txt

# On Linux/Mac:
# python3 -m venv gan_env
# source gan_env/bin/activate
# pip install -r requirements.txt


# ============================================================================
# STEP 2: VALIDATE INSTALLATION
# ============================================================================

# Run validation tests to ensure everything is set up correctly:
# python validate_project.py

# Expected output:
# ✓ Model Creation tests
# ✓ Forward pass tests
# ✓ Metrics calculation tests
# ✓ Data loading tests
# ✓ Sample visualizations generated


# ============================================================================
# STEP 3: CONFIGURE PROJECT
# ============================================================================

# Edit config.py to customize:

# Basic Settings:
DEVICE = "cuda"  # or "cpu"
SEED = 42

# Dataset Settings:
NUM_EPOCHS = 10  # Start with 10 for testing, increase for production
BATCH_SIZE = 16   # Reduce if running out of memory
NUM_WORKERS = 4   # For data loading

# Model Training Flags:
TRAIN_SRGAN = True      # Enable specific models
TRAIN_WGAN = True       # Only train what you need (saves time)
TRAIN_DCGAN = True
TRAIN_BASIC_GAN = True


# ============================================================================
# STEP 4: START TRAINING
# ============================================================================

# Option A: Quick Start (Easy)
# python quickstart.py
# - Uses default config settings
# - Shows progress bar and metrics
# - Perfect for testing the pipeline

# Option B: Custom Training (Flexible)
# python main.py --epochs 100 --device cuda
# - Full control over hyperparameters
# - Detailed logging
# - Ideal for serious training runs


# ============================================================================
# STEP 5: MONITOR TRAINING
# ============================================================================

# Watch the training progress:
# - Loss curves will be displayed in real-time
# - Checkpoints saved every 10 epochs
# - Results updated in outputs/ directory


# ============================================================================
# STEP 6: ANALYZE RESULTS
# ============================================================================

# After training completes, check:

# 1. Comparison Results (JSON):
#    outputs/comparison_results.json
#    Contains metrics for all models

# 2. Loss Curves:
#    outputs/{model_name}_loss_curves.png
#    Generator vs Discriminator loss over time

# 3. Sample Images:
#    outputs/{model_name}_first_iteration.png   (Epoch 1 samples)
#    outputs/{model_name}_last_iteration.png    (Final epoch samples)

# 4. Metrics Comparison:
#    outputs/metrics_comparison.png
#    Bar chart comparing all models

# 5. Model Checkpoints:
#    checkpoints/{model_name}.pth
#    Saved model weights for inference


# ============================================================================
# EXAMPLE USAGE IN YOUR OWN CODE
# ============================================================================

import torch
from models import SRGANGenerator
from utils import get_device

# Load a trained model
device = get_device()
generator = SRGANGenerator().to(device)
generator.load_state_dict(torch.load('checkpoints/srgan.pth', map_location=device))

# Generate super-resolved image
low_res = torch.randn(1, 3, 64, 64).to(device)
generator.eval()
with torch.no_grad():
    high_res = generator(low_res)


# ============================================================================
# TROUBLESHOOTING
# ============================================================================

# Problem: CUDA Out of Memory
# Solution: 
#   1. Reduce BATCH_SIZE in config.py
#   2. Reduce HR_SIZE for smaller images
#   3. Use CPU: set DEVICE = "cpu"

# Problem: Dataset download fails
# Solution:
#   1. Check internet connection
#   2. Install kagglehub: pip install --upgrade kagglehub
#   3. Ensure sufficient disk space

# Problem: Training is very slow
# Solution:
#   1. Ensure GPU is being used: check device output
#   2. Reduce NUM_WORKERS if I/O is bottleneck
#   3. Use smaller models or reduce NUM_EPOCHS for testing

# Problem: Import errors
# Solution:
#   1. Ensure you're in the correct directory (project root)
#   2. Verify virtual environment is activated
#   3. Reinstall dependencies: pip install -r requirements.txt --force-reinstall


# ============================================================================
# PROJECT STRUCTURE REFERENCE
# ============================================================================

"""
gan-comparison-sr/
│
├── README.md                    # Full documentation
├── GETTING_STARTED.py           # This file
├── requirements.txt             # Python dependencies
├── config.py                    # Project configuration
│
├── main.py                      # Main training orchestrator
├── quickstart.py                # Easy start script
├── validate_project.py          # Component validation tests
│
├── models/                      # GAN model implementations
│   ├── gan_models.py           # All architectures
│   └── __init__.py
│
├── data/                        # Dataset handling
│   ├── data_loader.py          # DIV2K/Flickr2K loaders
│   └── __init__.py
│
├── training/                    # Training loops
│   ├── trainer.py              # SRGANTrainer, WGANTrainer, etc.
│   └── __init__.py
│
├── evaluation/                  # Metrics & visualization
│   ├── metrics.py              # All evaluation functions
│   └── __init__.py
│
├── utils/                       # Utilities
│   ├── helpers.py              # Image, logging utilities
│   └── __init__.py
│
├── checkpoints/                 # Saved model weights
├── outputs/                     # Training results & plots
└── logs/                        # Training logs (optional)
"""


# ============================================================================
# NEXT STEPS
# ============================================================================

"""
After completing this guide:

1. Run validation: python validate_project.py
2. Start training: python quickstart.py
3. Review results: Check outputs/ directory
4. Experiment: Modify config.py and train again
5. Extend: Add new metrics or architectures as needed

For detailed information, see README.md
"""

print("""
╔═══════════════════════════════════════════════════════════════════════════════════════════════╗
║                                                                                               ║
║  📖 GAN COMPARISON PROJECT - GETTING STARTED                                                  ║
║                                                                                               ║
║  1. Install Dependencies:  pip install -r requirements.txt                                    ║
║  2. Validate Setup:        python validate_project.py                                         ║
║  3. Configure Project:     Edit config.py with your preferences                               ║
║  4. Start Training:        python quickstart.py                                               ║
║  5. Analyze Results:       Check outputs/ directory                                           ║
║                                                                                               ║
║  For detailed info, see: README.md                                                            ║
║                                                                                               ║
╚═══════════════════════════════════════════════════════════════════════════════════════════════╝
""")
