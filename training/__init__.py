"""Initialize training module"""
from .trainer import (
    GAN_Trainer, SRGANTrainer, WGANTrainer,
    DCGANTrainer, BasicGANTrainer
)

__all__ = [
    'GAN_Trainer', 'SRGANTrainer', 'WGANTrainer',
    'DCGANTrainer', 'BasicGANTrainer'
]
