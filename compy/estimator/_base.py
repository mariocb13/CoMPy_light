import os
from abc import ABC, abstractmethod
from ..utils import filename_to_dict, dict_to_filename, get_file_name

class Estimator(ABC):
    '''
    Base class for estimators
    '''

    @property
    @abstractmethod
    def software_name(self):
        pass
    
    @property
    @abstractmethod
    def accepts_mask(self):
        pass
    
    @abstractmethod
    def apply(self, in_path, output_dir):
        '''
        Parameters
        ----------
        in_path :  str
            Path to the input file/input folder
        output_dir : str
            Output directory
        '''
        pass

    @abstractmethod
    def generate_json():
        pass

    def get_output_name(self, fname, maps_suffix, output_dir):
        '''
        Filename format: sub-<sub>_ses-<ses>_run-<run>_maps_suffix
        Parameters
        ----------
        fname : str
            Input filename of the processing method
        maps_suffix : list of str
            Desired suffix for the filename
        output_dir : str
        ''' 

        fname = get_file_name(fname, rm_ext = True)
        dict_key, _ = filename_to_dict(fname)
        dict_copy = dict_key.copy()

        output_name = dict_to_filename(dict_copy, maps_suffix)
        return os.path.join(output_dir, output_name)