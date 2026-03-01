"""Initialize models module"""
from .gan_models import (
    SRGANGenerator, SRGANDiscriminator,
    WGANGenerator, WGANDiscriminator,
    DCGANGenerator, DCGANDiscriminator,
    BasicGANGenerator, BasicGANDiscriminator,
    ResidualBlock, UpsampleBlock
)

__all__ = [
    'SRGANGenerator', 'SRGANDiscriminator',
    'WGANGenerator', 'WGANDiscriminator',
    'DCGANGenerator', 'DCGANDiscriminator',
    'BasicGANGenerator', 'BasicGANDiscriminator',
    'ResidualBlock', 'UpsampleBlock'
]
