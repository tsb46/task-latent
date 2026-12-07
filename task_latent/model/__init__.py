"""
Modeling and analysis of latent task representations in fMRI data.
"""

from task_latent.model.basis import HRFBasis
from task_latent.model.xy_pls import XYPLSRegressor

__all__ = ["HRFBasis", "XYPLSRegressor"]
