"""
The :mod:`combrain.estimators` module includes different estimators for myelin estimation.
"""

from ._non_parametric_mwi import NonParametricMWF
from ._non_parametric_mwi import MWF_REMMI
from ._parametric_mwi import ParametricMWF
from ._fa_estimation import fitting_slice_FA_spline_method
from ._fa_estimation import fitting_slice_FA_brute_force
from ._fa_estimation import fitting_slice_parametric_FA_spline_method
from ._fa_estimation import fitting_slice_parametric_FA_brute_force

__all__ = [
    'NonParametricMWF',
    'MWF_REMMI',
    'ParametricMWF',
    'fitting_slice_FA_spline_method',
    'fitting_slice_FA_brute_force',
    'fitting_slice_parametric_FA_spline_method',
    'fitting_slice_parametric_FA_brute_force'
    ]
