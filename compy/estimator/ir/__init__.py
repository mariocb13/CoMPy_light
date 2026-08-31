"""
The :mod:`combrain.estimators` module includes different estimators for myelin estimation.
"""

from ._irFSE import irFSE
from ._irFSE import irFSE_REMMI

__all__ = [
    'irFSE',
    'irFSE_REMMI'
    ]