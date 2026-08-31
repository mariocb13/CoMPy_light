import os
import shutil
import copy
import subprocess

import SimpleITK as sitk
import numpy as np
import nibabel as nib

from ._preprocessing import Preprocess
from ..utils import dict_to_filename, filename_to_dict, rm_extension

class MRtrix3_dwibiasfield(Preprocess):
    """
    Recommended function
    """

    step_key = 'MRtrix_B'
    accepts_mask = True

    def __init__(self, ants_b = [100, 3], ants_c = [1000, 0], ants_s = 4, fmask = None, force = True, nThreads = None) -> None:
        super().__init__()
        self.ants_b = ants_b
        self.ants_c = ants_c
        self.ants_s = ants_s
        self.fmask = fmask
        self.force = force
        self.nThreads = nThreads

    def get_parameters(self):
        return copy.deepcopy(self.__dict__)
    
    def apply(self, in_path, output_dir, fbval = None, fbvec = None, fmask = None):
        if os.path.isdir(in_path):
            raise IsADirectoryError
        if fmask:
            self.fmask = fmask

        output_file = self.get_output_name(in_path, output_dir)

        cmd = r"dwibiascorrect ants {5} {6} -fslgrad {7} {8} -ants.b [{0},{1}] -ants.c [{2},{3}] -ants.s {4}".format(
            self.ants_b[0], self.ants_b[1], self.ants_c[0], self.ants_c[1], self.ants_s, in_path, output_file, fbvec, fbval
        )

        if self.fmask:
            cmd += " -mask {0}".format(self.fmask)
        if self.force:
            cmd += " -force"
        if self.nThreads:
            cmd += " -nthreads {0}".format(self.nThreads)

        subprocess.run(cmd, shell = True, check = True)
        return output_file

class N4BiasFieldCorrection(Preprocess):
    """
    N4BiasFieldCorrection is a N4 bias field correction algorithm that is based on the Insight Segmentation and Registration Toolkit (ITK).
    https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1N4BiasFieldCorrectionImageFilter.html#details

    Parameters
    ----------
    number_of_fitting_levels : int
        Number of fitting levels. Default: 4.
    number_of_iterations : int or list
        Number of iterations at each fitting level. Default: [50, 50, 30, 20]. If list,
        it ignores the number_of_fitting_levels parameter.
    shrink_factor : int
        Shrink factor. Default: 2.
    fmask : str
        Path to the mask file. Default: None.
    return_biasfield : bool
        If true, it returns the bias field. Default: False.
    single_debias_of_4d_volumes : bool
        If true, it performs a separated debias of each one of the 3D volumes in a 4D volume.
        Otherwise, it estimates the bias field from the first volume and applies the same to the
        others. Default: False.

    Notes
    -----
    - Since much of the image manipulation is done in the log space of the intensities, input images 
      with negative and small values (< 1) can produce poor results.

    - The original authors recommend performing the bias field correction on a downsampled version of the original image.
    """

    step_key = 'B'
    accepts_mask = True
        
    def __init__(self, number_of_fitting_levels = 4, number_of_iterations = [50, 50, 30, 20], shrink_factor = 2, fmask = None, return_biasfield = False,
                 single_debias_of_4d_volumes = False):
        self.number_of_fitting_levels = number_of_fitting_levels
        self.number_of_iterations = number_of_iterations
        self.shrink_factor = shrink_factor
        self.fmask = fmask
        self.return_biasfield = return_biasfield
        self.single_debias_of_4d_volumes = single_debias_of_4d_volumes

    def get_parameters(self):
        return copy.deepcopy(self.__dict__)
    
    def _sitk_to_np(self, sitk_image):
        array = sitk.GetArrayFromImage(sitk_image)
        array = np.moveaxis(array, np.arange(len(array.shape))[::-1], np.arange(len(array.shape)))
        return array
    
    def debias(self, in_path):
        input_image = sitk.ReadImage(in_path, sitk.sitkFloat32)
        
        if self.fmask:
            maskImage = sitk.ReadImage(self.fmask, sitk.sitkUInt8)
        else:
            maskImage = sitk.OtsuThreshold(input_image, 0, 1, 200)

        if self.shrink_factor > 1:
            image = sitk.Shrink(
                input_image, [self.shrink_factor] * input_image.GetDimension()
            )

            maskImage = sitk.Shrink(
                maskImage, [self.shrink_factor] * input_image.GetDimension()
            )
        else:
            image = input_image
                    

        corrector = sitk.N4BiasFieldCorrectionImageFilter()
        if type(self.number_of_iterations) is list:
            corrector.SetMaximumNumberOfIterations(self.number_of_iterations)
        else:
            corrector.SetMaximumNumberOfIterations(
                [int(self.number_of_iterations)] * self.number_of_fitting_levels
            )

        corrected_image = corrector.Execute(image, maskImage)
        log_bias_field  = corrector.GetLogBiasFieldAsImage(input_image)

        if self.shrink_factor > 1:
            corrected_image_full_resolution = input_image / sitk.Exp(log_bias_field)
        else:
            corrected_image_full_resolution = corrected_image
        
        return corrected_image_full_resolution, log_bias_field

    def apply(self, in_path, output_dir, fmask = None):

        if os.path.isdir(in_path):
            raise IsADirectoryError
        if fmask:
            self.fmask = fmask


        input_image_proxy = nib.load(in_path)
        ndims = len(input_image_proxy.shape)

        if ndims == 4:
            # Get the bias field from the first volume and applied it to the rest of the volumes
            input_image = input_image_proxy.get_fdata()
            corrected_image_full_resolution = np.zeros_like(input_image)
            log_bias_field = np.zeros_like(input_image)
            for i in range(input_image.shape[-1]):
                tmp_file = in_path.replace(".nii.gz", "_tmp.nii.gz")
                nib.save(nib.Nifti1Image(input_image[..., i], input_image_proxy.affine), tmp_file)
                if i == 0 or not self.single_debias_of_4d_volumes:
                    corrected_image, log_bias_field_vol = self.debias(tmp_file)
                    # To numpy
                    corrected_image = self._sitk_to_np(corrected_image)
                    log_bias_field_vol  = self._sitk_to_np(log_bias_field_vol)
                    corrected_image_full_resolution[..., i], log_bias_field[..., i] = corrected_image, log_bias_field_vol
                else:
                    input_3d_vol = nib.load(tmp_file).get_fdata()
                    corrected_image = input_3d_vol / np.exp(log_bias_field_vol)
                    corrected_image_full_resolution[..., i], log_bias_field[..., i] = corrected_image, log_bias_field_vol
                os.remove(tmp_file)
        else:
            corrected_image_full_resolution, log_bias_field = self.debias(in_path)
            corrected_image_full_resolution = self._sitk_to_np(corrected_image_full_resolution)
            log_bias_field = self._sitk_to_np(log_bias_field)

        output_file = self.get_output_name(in_path, output_dir)
        nib.save(nib.Nifti1Image(corrected_image_full_resolution, input_image_proxy.affine), output_file)

        if self.return_biasfield:
            dict_key, suffix_list = filename_to_dict(output_file)
            dict_key["desc"] = "BiasField"
            output_file_bias_field = dict_to_filename(dict_key, suffix_list) + ".nii.gz"
            output_file_bias_field = os.path.join(output_dir, output_file_bias_field)
            bias_field = np.exp(log_bias_field)
            nib.save(nib.Nifti1Image(bias_field, input_image_proxy.affine), output_file_bias_field)
        
        output = None
        if self.return_biasfield:
            output = (output_file, output_file_bias_field)
        else:
            output = output_file
        return output
        
class FAST_bias_field(Preprocess):
    """
    Wrapper for FSL FAST segmentation and bias field correction.
    Requires FSL to be installed.

    Parameters
    ----------
    n_tissue : int
        Number of tissue-type classes. Default: 2.
    n_iter : int
        Number of main-loop iterations during bias field removal. Default: 4.
    bias_smoothing : int
        Bias field smoothing extent (FWHM) in mm. Default: 2.
    img_type : int
        Image type (1=T1, 2=T2, 3=PD, 4=custom). Default: 2.
    n_channels : int
        Number of channels. Default: 1.
    output_dir : str
        Output directory. Default: None.

    References
    ----------
    https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FAST
        
    """
    step_key = 'B'
    accepts_mask = False

    def __init__(self, n_tissue = 2, n_iter = 4, bias_smoothing = 2, img_type = 2, n_channels = 1, return_biasfield = False):
        self.n_tissue = n_tissue
        self.n_iter = n_iter
        self.bias_smoothing = bias_smoothing
        self.img_type = img_type
        self.n_channels = n_channels
        self.return_biasfield = return_biasfield

    def get_parameters(self):
        return copy.deepcopy(self.__dict__)
    
    def apply(self, in_path, output_dir):
        
        if os.path.isdir(in_path):
            raise IsADirectoryError

        cmd = "fast -n {0} -I {1} -l {2} -t {3} -b -B -o {4} {5}".format(
            self.n_tissue, self.n_iter, self.bias_smoothing,
            self.img_type, rm_extension(in_path), rm_extension(in_path)
        )

        subprocess.run(cmd, shell = True, check = True)
        
        # Corrected image
        output_tmp_file = in_path.replace(".nii.gz", "_restore.nii.gz")
        output_file = self.get_output_name(in_path, output_dir)
        shutil.move(output_tmp_file, output_file)

        # Bias field
        dict_key, suffix_list = filename_to_dict(output_file)
        dict_key["desc"] = "BiasField"
        output_file_bias_field = dict_to_filename(dict_key, suffix_list) + ".nii.gz"
        output_file_bias_field = os.path.join(output_dir, output_file_bias_field)
        shutil.move(in_path.replace(".nii.gz", "_bias.nii.gz"), output_file_bias_field)

        output = None
        if self.return_biasfield:
            output = (output_file, output_file_bias_field)
        else:
            output = output_file
        return output