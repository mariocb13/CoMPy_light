"""
The :mod:`combrain.preprocessing` module includes denoising and masking methods
"""

from ._preprocessing import Pipeline
from ._preprocessing import Checkpoint
from ._mask import MaskDipy
from ._mask import MaskSAM2D
from ._mask import MaskSAM2D_interactive
from ._mask import MaskRATS
from ._mpdenoise import tMPPCA
from ._mpdenoise import MPPCA_Does
from ._mpdenoise import MPPCA_Veraart
from ._mpdenoise import MPPCA_dipy
from ._degibbs import Degibbs
from ._stack import Stack
from ._stack import ComplexStack
from ._stack import DWIStack
from ._stack import RemoveB0s
from ._stack import Unstack
from ._operator import ExpandAxis
from ._operator import Divide
from ._operator import Magnitude
from ._operator import AccumulativeAverage
from ._operator import Average
from ._operator import Lambda
from ._operator import Multiply
from ._operator import Pooling
from ._operator import AverageihMT
from ._eddy import TopUp
from ._eddy import Eddy
from ._bias_field import MRtrix3_dwibiasfield
from ._bias_field import N4BiasFieldCorrection
from ._bias_field import FAST_bias_field
from ._interpolator import ZeroFillInterpolator
from ._interpolator import ResizeVolume
from ._interpolator import ResampleVolume2Reference
from ._registration import resample_image_sitk
from ._registration import ElastixRegistration
from ._registration import ihMT_MoCo
from ._filter import MedianFilter
from ._filter import GaussianFilter
from ._filter import PolynomialFilter

__all__ = [
    'Pipeline',
    'Checkpoint',
    'MaskDipy',
    'MaskSAM2D',
    'MaskSAM2D_interactive',
    'tMPPCA',
    'MPPCA_Veraart',
    'MPPCA_dipy',
    'Degibbs',
    'Stack',
    'ComplexStack',
    'ExpandAxis',
    'DWIStack',
    'RemoveB0s',
    'Unstack',
    'Divide',
    'Magnitude',
    'Multiply',
    'AccumulativeAverage',
    'Average',
    'Lambda',
    'Pooling',
    'AverageihMT',
    'TopUp',
    'Eddy',
    'N4BiasFieldCorrection',
    'FAST_bias_field',
    'ZeroFillInterpolator',
    'ResizeVolume',
    'ResampleVolume2Reference',
    'resample_image_sitk',
    'ElastixRegistration',
    'ihMT_MoCo',
    'MRtrix3_dwibiasfield',
    'MedianFilter',
    'GaussianFilter',
    'PolynomialFilter',
    ]
