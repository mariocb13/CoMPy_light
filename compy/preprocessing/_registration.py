import os
import subprocess

import SimpleITK as sitk 
import itk as itk
import numpy as np
import nibabel as nib
from ._preprocessing import Preprocess
from ..utils import DEFAULT

class ElastixRegistration(Preprocess):
    """
    It registers a stack of N-D images to a reference image using the elastix library.
    The reference image is one of the images in the stack.
    If the input is complex, it computes the magnitude of the images, registers the magnitude images and applies the
    estimated transformation to the real and imaginary parts of the images.

    Attributes
    ----------
    fixed_image_idx : int
        Index of the fixed image in the stack. E.g. 0 for the first image. in the stack.
        If None, 'groupwise' registration is performed if parameter object is None. Groupwise registration is a method
        to register a set of images to a common space, without the need to define a reference image.
        https://github.com/InsightSoftwareConsortium/ITKElastix/blob/main/examples/ITK_Example06_GroupwiseRegistration.ipynb
    fmask_fixed : str
        Path to the fixed mask. If None, no mask is used.
    fmask_moving : str
        Path to the moving mask. If None, no mask is used.
    parameter_object : elastix.ParameterObject
        Parameter object for elastix. If None, the default 'groupwise' parameter object is used.
    log_to_console : bool
        If True, the output of elastix is logged to the console. It increases the registration time.
        The default is False.
    log_to_file : bool
        If True, the output of elastix is logged to a file in the log_dir. The output file is named elastix.log.
        The default is False.
    log_dir : str
        Path to the directory where the log file is saved if log_to_file is true. It also saves the output
        nifti file if indicated in the parameter object (named as result.nii) and the estimated transform 
        parameters (named as TransformParameters.*.txt). The default is "".
    verbose : bool
        If True, the progress of the registration is printed to the console. The default is False.
    """

    step_key = 'R'
    accepts_mask = False # Does not accept masks in the apply method
        
    def __init__(self, fixed_image_idx = None, fmask_fixed = None, fmask_moving = None,
                 parameter_object = None, log_to_console = False, log_to_file = False, 
                 log_dir =  "", verbose = False):
        
        self.fixed_image_idx  = fixed_image_idx
        self.fmask_fixed      = fmask_fixed
        self.fmask_moving     = fmask_moving
        self.parameter_object = parameter_object
        self.log_to_console   = log_to_console
        self.log_to_file      = log_to_file
        self.log_dir          = log_dir
        self.verbose          = verbose

    def get_parameters(self):
        params = {}
        return params

    def _get_elastix_input(self, vol_itk):
        if self.fixed_image_idx is None:
            fixed_image  = vol_itk
            moving_image_list = [vol_itk]
        else:
            fixed_image = vol_itk[self.fixed_image_idx]
            moving_image_list = [vol_itk[i] for i in range(vol_itk.shape[0]) if i != self.fixed_image_idx]

        if self.fmask_fixed:
            fixed_mask = itk.imread(self.fmask_fixed).astype(itk.UC)
        else:
            fixed_mask = None

        if self.fmask_moving:
            moving_mask = itk.imread(self.fmask_moving).astype(itk.UC)
        else:
            moving_mask = None

        return fixed_image, moving_image_list, fixed_mask, moving_mask

    def _join_series(self, image_list):
        """
        Join a list of images into a single image.

        Parameters
        ----------
        image_list : list
            List of SimpleITK images.

        Returns
        -------
        joined_image : np.ndarray 
            Joined image.
        """
        image_list = [np.asanyarray(image) for image in image_list]
        joined_image = np.stack(image_list, axis = 0)

        return joined_image

    def apply(self, in_path, output_dir):
        if os.path.isdir(in_path):
            raise IsADirectoryError
        
        if self.parameter_object is None and self.fixed_image_idx is None:
            parameter_object = itk.ParameterObject.New()
            groupwise_parameter_map = parameter_object.GetDefaultParameterMap('groupwise')
            parameter_object.AddParameterMap(groupwise_parameter_map)
            self.parameter_object = parameter_object
        elif self.parameter_object is None and self.fixed_image_idx:
            parameter_object = itk.ParameterObject.New()
            parameter_map = parameter_object.GetDefaultParameterMap('rigid')
            parameter_object.AddParameterMap(parameter_map)
            self.parameter_object = parameter_object

        # Read the input image
        # vol_itk = itk.imread(in_path)
        is_complex = False
        vol_sitk = sitk.ReadImage(in_path) # sitk handle complex images better
        vol_np   = sitk.GetArrayFromImage(vol_sitk)

        if vol_np.dtype == np.complex64 or vol_np.dtype == np.complex128:
            is_complex = True
            vol_real = np.real(vol_np)
            vol_imag = np.imag(vol_np)
            vol_np   = np.abs(vol_np)

        vol_itk = np2itk(vol_np, spacing = vol_sitk.GetSpacing(), origin = vol_sitk.GetOrigin(), direction = vol_sitk.GetDirection())
        fixed_image, moving_image_list, fixed_mask, moving_mask = self._get_elastix_input(vol_itk)

        output_image = []
        output_parameters = []
        for i, moving_image in enumerate(moving_image_list):
            if self.verbose:
                print(f'Processing image {i+1} of {len(moving_image_list)-1}')

            try:
                result_image, tform_parameter = itk.elastix_registration_method(
                    fixed_image,
                    moving_image,
                    parameter_object = self.parameter_object,
                    fixed_mask       = fixed_mask,
                    moving_mask      = moving_mask,
                    log_to_console   = self.log_to_console,
                    log_to_file      = self.log_to_file,
                    output_directory = self.log_dir)
            except Exception as e:
                print(f'Error in image {i+1} of {len(moving_image_list)} - Could not register the image.')
                result_image = moving_image
                tform_parameter = None
            
            output_image.append(result_image)
            output_parameters.append(tform_parameter)

        # Put in the list the fixed image in the position of the fixed image
        output_image.insert(self.fixed_image_idx, fixed_image)
        output_image = self._join_series(output_image)
        output_image = np.moveaxis(output_image, np.arange(output_image.ndim), np.arange(output_image.ndim)[::-1])

        if is_complex:
            output_image_real = []
            output_image_imag = []
            vol_real = np2itk(vol_real, vol_sitk.GetSpacing(), vol_sitk.GetOrigin(), vol_sitk.GetDirection())
            vol_imag = np2itk(vol_imag, vol_sitk.GetSpacing(), vol_sitk.GetOrigin(), vol_sitk.GetDirection())

            fixed_image_real, moving_image_list_real, _, _ = self._get_elastix_input(vol_real)
            fixed_image_imag, moving_image_list_imag, _, _ = self._get_elastix_input(vol_imag)

            for tform_parameter, moving_image_real, moving_image_imag in zip(output_parameters, moving_image_list_real, moving_image_list_imag):
                if tform_parameter is None:
                    result_real = moving_image_real
                    result_imag = moving_image_imag
                else:
                    result_real = itk.transformix_filter(moving_image_real, tform_parameter)
                    result_imag = itk.transformix_filter(moving_image_imag, tform_parameter)
                    
                output_image_real.append(result_real)
                output_image_imag.append(result_imag)

            # Put in the list the fixed image in the position of the fixed image
            output_image_real.insert(self.fixed_image_idx, fixed_image_real)
            output_image_imag.insert(self.fixed_image_idx, fixed_image_imag)
            output_image_real = self._join_series(output_image_real)
            output_image_imag = self._join_series(output_image_imag)

            output_image = output_image_real + 1j*output_image_imag
            output_image = np.moveaxis(output_image, np.arange(output_image.ndim), np.arange(output_image.ndim)[::-1])
                
        proxy = nib.load(in_path)
        output_file = self.get_output_name(in_path, output_dir)
        nib.save(nib.Nifti1Image(output_image, proxy.affine), output_file)
        return output_file

class TransformixRegistration(Preprocess):
    """
    It applies the N-D transformation estimated by elastix to a stack of (N-1)-D images concatenated
    along its last dimension. If the input is complex, it applies the estimated transformation
    to the real and imaginary parts of the images.

    Attributes
    ----------
    tform_objects : list
        List of elastix.TransformixParameterObject. If the list has only one element, the same transformation is applied
        to all the images in the stack. If the list has the same length as the number of images in the stack, each
        transformation is applied to the corresponding image. If one of the elements is None, the corresponding image is
        not transformed.
    verbose : bool
        If True, the progress of the registration is printed to the console. The default is False.
    """

    step_key = 'Rt'
    accepts_mask = False # Does not accept masks in the apply method
        
    def __init__(self, tform_objects = None, verbose = False):
        print("Warning: TransformixRegistration has not been tested yet.")

        if not isinstance(tform_objects, list):
            tform_objects = [tform_objects]

        self.tform_objects = tform_objects
        self.verbose          = verbose

    def get_parameters(self):
        params = {}
        return params
    
    def _get_transformix_input(self, vol_itk):
        moving_image_list = [vol_itk[i] for i in range(vol_itk.shape[0])]
        return moving_image_list
    
    def _join_series(self, image_list):
        """
        Join a list of images into a single image.

        Parameters
        ----------
        image_list : list
            List of SimpleITK images.

        Returns
        -------
        joined_image : np.ndarray 
            Joined image.
        """
        image_list = [np.asanyarray(image) for image in image_list]
        joined_image = np.stack(image_list, axis = 0)

        return joined_image

    def _reg_stack(self, vol_itk):
        moving_image_list = self._get_transformix_input(vol_itk)
        output_image = []
        for i, moving_image in enumerate(moving_image_list):
            if self.verbose:
                print(f'Processing image {i+1} of {len(moving_image_list)-1}')
            
            if len(self.tform_objects) == 1:
                tform_param = self.tform_objects[0]
            else:
                tform_param = self.tform_objects[i]

            if tform_param is None:
                output_image.append(moving_image)
                continue

            result_image = itk.transformix_filter(moving_image, tform_param)
            output_image.append(result_image)

        output_image = self._join_series(output_image)
        output_image = np.moveaxis(output_image, np.arange(output_image.ndim), np.arange(output_image.ndim)[::-1])
        return output_image
    
    def apply(self, in_path, output_dir):
        if os.path.isdir(in_path):
            raise IsADirectoryError

        # Read the input image
        is_complex = False
        vol_sitk = sitk.ReadImage(in_path) # sitk handle complex images better
        vol_np   = sitk.GetArrayFromImage(vol_sitk)

        if vol_np.dtype == np.complex64 or vol_np.dtype == np.complex128:
            is_complex = True
            vol_real = np.real(vol_np)
            vol_imag = np.imag(vol_np)

        if not is_complex:
            vol_itk = np2itk(vol_np, spacing = vol_sitk.GetSpacing(), origin = vol_sitk.GetOrigin(), direction = vol_sitk.GetDirection())
            output_image = self._reg_stack(vol_itk)
        else:
            vol_real = np2itk(vol_real, spacing = vol_sitk.GetSpacing(), origin = vol_sitk.GetOrigin(), direction = vol_sitk.GetDirection())
            vol_imag = np2itk(vol_imag, spacing = vol_sitk.GetSpacing(), origin = vol_sitk.GetOrigin(), direction = vol_sitk.GetDirection())
            output_real = self._reg_stack(vol_real)
            output_imag = self._reg_stack(vol_imag)
            output_image = output_real + 1j*output_imag

        proxy = nib.load(in_path)
        output_file = self.get_output_name(in_path, output_dir)
        nib.save(nib.Nifti1Image(output_image, proxy.affine), output_file)
        return output_file

# TODO: Test this class
class ihMT_MoCo(Preprocess):
    step_key = 'RihMT'
    accepts_mask = False # Does not accept masks in the apply method
        
    def __init__(self, n_threads = None, ref_idx = None, single_idx = None,
                 dual_idx = None, mask = None, keep_temp_files = False):
        """
        It registers the single and dual inversion recovery ihMT images to the reference image.
        
        Parameters
        ----------
        n_threads : int
            Number of threads to use in the registration. The default is None.
        ref_idx : list of int
            Index of the MT reference volume(s) in the 4D input stack. The default is None -> 1.
        single_idx :  list of int
            Index of the MT single volumes in the 4D input stack. The default is None -> 2,4,6,...,N-1.
        dual_idx :  list of int
            Index of the MT dual volumes in the 4D input stack. The default is None -> 3,5,7,...,N.
        mask : list of str
            Path to the mask images. The default is None.
            Example: mask = ['mask_ref.nii', 'mask_single.nii', 'mask_dual.nii']
        keep_temp_files : bool
            If True, the temporary files are kept. The default is False.

        References
        ----------
        [1] Soustelle et al., A Motion Correction Strategy for Multi-Contrast based 3D parametric imaging:
            Application to Inhomogeneous Magnetization Transfer (ihMT), xxx, 2020       
        """

        self.n_threads = n_threads
        self.ref_idx = ref_idx
        self.single_idx = single_idx
        self.dual_idx = dual_idx
        self.mask = mask
        self.keep_temp_files = keep_temp_files

    def get_parameters(self):
        params = {}
        return params
    
    def apply(self, in_path, output_dir):
        if os.path.isdir(in_path):
            raise IsADirectoryError
        dummy_masks = False

        proxy = nib.load(in_path)
        nvols = proxy.shape[-1]
        vol_size = proxy.shape[:-1]

        if self.ref_idx is None:
            ref_idx = 1
        else:
            ref_idx = self.ref_idx

        if self.single_idx is None:
            single_idx = list(range(2, nvols, 2))
        else:
            single_idx = self.single_idx

        if self.dual_idx is None:
            dual_idx = list(range(3, nvols, 2))
        else:
            dual_idx = self.dual_idx

        if self.mask is None:
            dummy_masks = True
            masks_ref = [np.ones(vol_size) for _ in range(3)]
            masks_path = [os.path.join(output_dir, f'mask_{i}.nii') for i in range(3)]
            for mask, mask_path in zip(masks_ref, masks_path):
                nib.save(nib.Nifti1Image(mask, proxy.affine), mask_path)
        else:
            masks_path = self.mask

        output_file = self.get_output_name(in_path, output_dir)

        # Register the images
        cmd =  [os.path.join(DEFAULT.ihMT_proc_dir, 'ihMT_MoCo.sh'), '-i', in_path, '-o', output_file, '-n', str(self.n_threads), '-f', '0.6']
        cmd += ['-R', str(ref_idx), '-S', str(single_idx), '-D', str(dual_idx)]
        cmd += ['-m', masks_path[0], masks_path[1], masks_path[2]]
        subprocess.run(cmd, check = True)

        if dummy_masks:
            for mask_path in masks_path:
                os.remove(mask_path)

def np2itk(np_image, spacing = None, origin = None, direction = None):
    """
    Convert a numpy array to a SimpleITK image.

    Parameters
    ----------
    np_image : np.ndarray
        Numpy array.
    spacing : tuple
        Voxel spacing. The default is None.
    origin : tuple
        Image origin. The default is None.
    direction : tuple
        Image direction. The default is None.
    ttype : itk.Image type
        Image type. The default is None.

    Returns
    -------
    itk_image : SimpleITK image
        SimpleITK image.
    """

    image_dimension = np_image.ndim
    itk_image = itk.GetImageFromArray(np_image)
    if spacing:
        itk_image.SetSpacing(list(spacing))
    if origin:
        itk_image.SetOrigin(origin)
    if direction:
        itk_image.SetDirection(itk.GetMatrixFromArray(np.reshape(np.array(direction), [image_dimension, image_dimension])))
    return itk_image

def sitk2np(sitk_image):
    """
    Convert a SimpleITK image to a numpy array.

    Parameters
    ----------
    sitk_image : SimpleITK image
        SimpleITK image.

    Returns
    -------
    np_image : np.ndarray
        Numpy array.
    """
    np_image = sitk.GetArrayFromImage(sitk_image)
    return np_image

def resample_image_sitk(input_fname, output_size, output_origin, output_spacing, output_direction, interpolator = sitk.sitkBSpline, default_pixel_value = 0):
    """
    Resample an image using SimpleITK.

    Parameters
    ----------
    input_fname : str or SimpleITK image
        Path to the input image or SimpleITK image.
    output_size : tuple
        Output image size.
    output_origin : tuple
        Output image origin.
    output_spacing : tuple
        Output image spacing.
    output_direction : tuple
        Output image direction.
    interpolator : SimpleITK interpolator
        Interpolator to use for resampling. Examples are:
        - sitk.sitkNearestNeighbor
        - sitk.sitkLinear
        - sitk.sitkBSpline
    default_pixel_value : float
        Default pixel value for points outside the input image. The default is 0.

    Returns
    -------
    resampled : SimpleITK image
        Resampled image.

    TODO: Add support for extrapolation beyond the input image.
    """

    if isinstance(input_fname, str):
        input_image = sitk.ReadImage(input_fname)
    else:
        input_image = input_fname

    # Check if the input image has the same dimension as the output size
    if input_image.GetDimension() != len(output_size):
        # print("The output size has a different dimension than the input image. Dropping the extra dimensions.")
        output_direction_tmp = np.array(output_direction).reshape(len(output_size), len(output_size))
        output_direction_tmp = output_direction_tmp[:input_image.GetDimension(), :input_image.GetDimension()]
        output_direction = output_direction_tmp.flatten()

        output_size = output_size[:input_image.GetDimension()]
        output_origin = output_origin[:input_image.GetDimension()]
        output_spacing = output_spacing[:input_image.GetDimension()]
        
    resample = sitk.ResampleImageFilter()
    resample.SetSize(output_size)
    resample.SetOutputOrigin(output_origin)
    resample.SetOutputSpacing(output_spacing)
    resample.SetOutputDirection(output_direction)
    resample.SetInterpolator(interpolator)
    resample.SetDefaultPixelValue(default_pixel_value)
    # resample.UseNearestNeighborExtrapolatorOn()
    resampled = resample.Execute(input_image)
    return resampled
