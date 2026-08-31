import json
import nibabel as nib
import numpy as np

from .._base import Estimator
from ...preprocessing import GaussianFilter
from ...utils import DEFAULT

class ReceiveSens(Estimator):
    """
    Estimate the receive sensitivity map using the method described in

    "Correction of inter-scan motion artifacts in quantitative R1 mapping 
    by accounting for receive coil sensitivity effects" D. Papp et al. 2015

    This method generates a receive sensitivity map by combining two low resolution
    images collected sequentially by two different RF coils in receive mode 
    (the body and the head coil) with otherwise identical acquisition parameters.
    To correct for dynamic changes in the receive sensitivity over time due to, for example,
    subject motion, separate receive sensitivity maps may be acquired for each
    anatomical acquisition in a file collection.
    """

    accepts_mask = True
    software_name = "CoMPy"
    
    def __init__(self, smoothing_fwhm = 12, path_to_mask = None):
        """
        Parameters
        ----------
        smoothing_fwhm : float
            Full width at half maximum of the Gaussian smoothing kernel in mm.
            12 mm is the default value used in the original paper
        path_to_mask : str
            Path to the mask to apply to the receive sensitivity map
        """

        self.smoothing_fwhm = smoothing_fwhm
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
        remove_params = ['path_to_mask']
        [parameters.pop(p) for p in remove_params]
        metadata = {
            'Sources' : paths,
            'EstimationSoftware': 'CoMPy',
            'Parameters': parameters
            }
        
        outfile = output_name + '.json'
        with open(outfile, "w") as f:
            json.dump(metadata, f, indent=4)
        return outfile
    
    def apply(self, receive_coil_vol_path, transmision_coil_vol_path, output_dir, path_to_mask=None):
        """
        Parameters
        ----------
        receive_coil_vol_path : str
            Path to the receive coil volume
        transmision_coil_vol_path : str
            Path to the transmission coil volume
        path_to_mask : str (optional)
            Path to the mask to apply to the receive sensitivity map
        """
        proxy_receive = nib.load(receive_coil_vol_path)
        proxy_transmission = nib.load(transmision_coil_vol_path)

        # Get the data
        receive_data = proxy_receive.get_fdata()
        transmission_data = proxy_transmission.get_fdata()

        if not self.path_to_mask:
            self.path_to_mask = path_to_mask

        if not self.path_to_mask:
            mask = np.ones(proxy_receive.shape, dtype=bool)
        else:
            mask = nib.load(self.path_to_mask).get_fdata().squeeze().astype(bool)

        # Calibration images were then smoothed with a Gaussian smoothing kernel
        # with a full width at half maximum of 12 mm
        voxel_size = proxy_receive.header.get_zooms()
        fwhm = self.smoothing_fwhm / np.array(voxel_size)
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))

        # Apply the filter
        filter = GaussianFilter(sigma=sigma, ndims=3)
        receive_data = filter.filter(receive_data, mask)
        transmission_data = filter.filter(transmission_data, mask)

        # Calculate the sensitivity map
        sens_map = receive_data / transmission_data
        # Apply the mask
        sens_map[~mask] = 0
        # Save the sensitivity map
        output_proxy = nib.Nifti1Image(sens_map, proxy_receive.affine, proxy_receive.header)
        output_file = self.get_output_name(receive_coil_vol_path, ["RB1map"], output_dir)

        self.generate_json([receive_coil_vol_path, transmision_coil_vol_path], output_file + '.json')
        nib.save(output_proxy, output_file + '.nii.gz')
        return output_file