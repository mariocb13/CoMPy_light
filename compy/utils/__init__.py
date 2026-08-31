"""
The :mod:`combrain.utils` module includes
"""

from ._utils import DEFAULT
from ._filenames import is_substring
from ._filenames import rm_extension
from ._filenames import get_file_name
from ._filenames import filename_to_dict
from ._filenames import dict_to_filename
from ._filenames import group_filenames_by_collection
from ._folder import remove_contents
from ._folder import create_folder_with_timestamp
from ._array import split_axes
from ._io import load_nifti
from ._io import save_nifti
from ._nifiti import stack_nifti_files
from ._nifiti import concatenate_nifti_files
from ._matlab2python import matlab_array_to_numpy

__all__ = [
    'DEFAULT', 
    'is_substring',
    'rm_extension',
    'get_file_name',
    'filename_to_dict',
    'dict_to_filename',
    'group_filenames_by_collection',
    'remove_contents',
    'create_folder_with_timestamp',
    'split_axes',
    'load_nifti',
    'save_nifti',
    'stack_nifti_files',
    'concatenate_nifti_files',
    'matlab_array_to_numpy',
    ]