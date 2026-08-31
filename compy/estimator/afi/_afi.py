import json
import numpy as np
import nibabel as nib

from .._base import Estimator
from ...preprocessing import PolynomialFilter
from ...utils import DEFAULT

class AFI(Estimator):
    """
    """

    accepts_mask = True
    software_name = "CoMPy"
    
    def __init__(self, nominal_FA, TR1, TR2, filter = None, path_to_mask = None):
        """
        Parameters
        ----------
        nominal_FA : float
            Nominal flip angle in degrees
        TR1 : float
            Repetition time of the first AFI image
        TR2 : float
            Repetition time of the second AFI image
        filter : Preprocess.Filter
            Filter to apply to the B1 map
        path_to_mask : str
            Path to the mask to apply to the B1 map
        """

        self.nominal_FA = nominal_FA
        self.TR1 = TR1
        self.TR2 = TR2
        self.filter = filter
        self.path_to_mask = path_to_mask

    def generate_json(self, sources, output_name):
        if type(sources) != list:
            sources = [sources]
        sources.append(self.path_to_mask)
        
        paths = []
        data_dir = DEFAULT.base_dir
        for source in sources:
            if data_dir in source:
                source.replace(data_dir, '')
            paths.append(source)

        parameters = self.__dict__.copy()
        remove_params = ['path_to_mask', 'filter']
        [parameters.pop(p) for p in remove_params]
        metadata = {
            'Sources' : paths,
            'EstimationSoftware': 'CoMPy',
            'Parameters': parameters
            }
        
        outfile = output_name + '.json'
        with open(outfile, "w") as f:
            json.dump(metadata, f, indent = 4)
            
    def apply(self, in_path, output_dir, path_to_mask = None):
        """
        Parameters
        ----------
        in_path : str
            Path to the input AFI dataset - 4D nifti file with 2 volumes (AFIData1, AFIData2)
        """
        proxy = nib.load(in_path)
        data =  proxy.get_fdata()
        data = data.squeeze()

        if not self.path_to_mask:
            self.path_to_mask = path_to_mask

        if not self.path_to_mask:
            mask = np.ones(data.shape[:3], dtype=bool)
        else:
            mask = nib.load(self.path_to_mask).get_fdata().squeeze()

        n = self.TR2 / self.TR1
        r = np.abs(data[..., 1] / data[..., 0])
        cos_arg = (r * n - 1) / (n - r)
        # Filter out cases where r > 1 (considered noise)
        cos_arg = np.where(r <= 1, cos_arg, 1)
        AFImap = np.degrees(np.arccos(cos_arg))

        B1map_raw =  AFImap / self.nominal_FA

        # Remove 'spurious' points to reduce edge effects
        B1map_nospur = B1map_raw.copy()
        B1map_nospur[(B1map_nospur < 0.6) | np.isnan(B1map_nospur)] = 0.6  # Set 'spurious' values to 0.6

        # Smooth the B1 map
        if not self.filter:
            self.filter = PolynomialFilter(order = 6, ndims = 3)
        B1map_filt, _ = self.filter.filter(B1map_nospur, mask)

        output_name = self.get_output_name(in_path, ["TB1map"], output_dir) 
        nib.save(nib.Nifti1Image(B1map_filt,  proxy.affine, proxy.header), output_name + '.nii.gz')
        self.generate_json(in_path, output_name)

        return B1map_filt