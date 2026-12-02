"""Optical forward modelling for WaveSR.

Submodules
----------
operator      A_φ: warp -> PSF -> decimate -> photometric, with an exact adjoint
field         smooth interpolation of PSF parameters over the image field
calibration   estimate PSF / photometric params from Train+val only (D0..D3)
registration  prediction-independent local registration and reliability masks

The design rule for the whole package: nothing here is trained jointly with the
SR network during a normal run.  Parameters are estimated offline, versioned, and
loaded frozen.  That is what keeps "optics" from becoming another free network
that has to be disentangled from every other change.
"""

from .operator import (ForwardModel, GaussianPSF, Photometric, SubpixelWarp,
                       decimate, decimate_adjoint)

__all__ = [
    "ForwardModel", "GaussianPSF", "Photometric", "SubpixelWarp",
    "decimate", "decimate_adjoint",
]
