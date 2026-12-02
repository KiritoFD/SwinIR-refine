"""Physics-informed losses (additive, mask-weighted, off by default).

See `optical.py` for the derivation and for why each term is shaped the way it
is.  This package exists so that `train_pixel.py` can add physics without its
own loss file growing another few hundred lines of one-off experiments.
"""

from .optical import (charbonnier, forward_loss, geo_loss, grad_ratio,
                      photo_loss, physics_losses)

__all__ = ["charbonnier", "forward_loss", "geo_loss", "grad_ratio",
           "photo_loss", "physics_losses"]
