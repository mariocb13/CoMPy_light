import os
import nibabel as nib
import SimpleITK as sitk
import numpy as np
from scipy.signal.windows import tukey, general_gaussian
from ._preprocessing import Preprocess

class ZeroFillInterpolator(Preprocess):
    """
    ZeroFillInterpolator is a class that interpolates an image to a target shape using k-space zero-filling.

    Parameters
    ----------
    target_shape : tuple
        The target shape of the output image.
    axes : tuple, optional
        The axes to interpolate. If None, all axes are interpolated.
    apodization_fn : callable or string, optional
        The apodization function to apply to the k-space before interpolation. If None, no apodization is applied.
        If a string, it must be one of 'tukey' or 'general_gaussian'.
    return_abs : bool, optional
        Whether to return the absolute value of the interpolated image.
    """

    step_key = 'I'
    accepts_mask = False

    def __init__(self, target_shape, axes = None, apodization_fn = None, return_abs = True):
        self.target_shape = target_shape
        self.axes = axes
        self.apodization_fn = apodization_fn
        self.return_abs = return_abs

    def get_parameters(self):
        return {
            'target_shape': self.target_shape,
            'axes': self.axes,
        }

    def apply(self, in_path, output_dir):
        """
        Perform the interpolation.

        Parameters
        ----------
        in_path : str
            The path to the input image.
        output_dir : str
            The output directory.

        Returns
        -------
        str
            The path to the interpolated image.
        """
        if os.path.isdir(in_path):
            raise ValueError('ZeroFillInterpolator does not support directories')
        
        img    = nib.load(in_path)
        affine = img.affine 
        data = np.asanyarray(img.dataobj) # get the data as it's encoded on disk.
        zooms = img.header.get_zooms()

        # Apply nFFT with the kwargs
        kspace = np.fft.fftn(data, axes=self.axes)
        kspace = np.fft.ifftshift(kspace, axes=self.axes)

        # If apodization function is provided, apply it
        if self.apodization_fn is not None:
            if self.apodization_fn == "tukey":
                kspace = apodize_tukeywindow(kspace, alpha=0.25, dimensionality=len(self.target_shape))
            elif self.apodization_fn == "general_gaussian":
                kspace = apodize_generalgaussian(kspace, p=6, sig=50, dimensionality=len(self.target_shape))
            else: # Assume it's a custom function
                kspace = self.apodization_fn(kspace, dimensionality=len(self.target_shape))

        image_interpolated = np.fft.ifftn(kspace, s=self.target_shape, axes=self.axes)
        # image_interpolated = np.fft.fftshift(image_interpolated, axes=self.axes)
        if self.return_abs:
            image_interpolated = np.abs(image_interpolated)
        
        # Rescale the output affine matrix
        input_shape = np.array(data.shape)
        input_shape = input_shape[self.axes]
        target_shape = np.array(self.target_shape)

        zoom_factor = input_shape / target_shape
        if len(zoom_factor.shape) > 1:
            zoom_factor = zoom_factor[0]
        zooms = zooms[:len(input_shape)] * zoom_factor
        

        if len(zooms) < 3:
            zooms = np.concatenate([zooms, [1]])
            input_shape = np.concatenate([input_shape, [1]])
            target_shape = np.concatenate([target_shape, [1]])


        new_affine = nib.affines.rescale_affine(affine, input_shape, zooms, target_shape)
        
        # Save the interpolated image
        output_file = self.get_output_name(in_path, output_dir)
        nib.save(nib.Nifti1Image(image_interpolated, new_affine), output_file)
        return output_file
    
class ResizeVolume(Preprocess):
    """
    ResizeVolume is a class that resizes an image to a target shape or voxel size
    using SimpleITK's Resample function.

    Parameters
    ----------
    target_shape : tuple, optional
        The target shape of the output image.
    target_voxel : tuple, optional
        The target voxel size of the output image.
    interpolator_sitk : int, optional
        The interpolator to use for resampling. Default is sitk.sitkBSpline3.

    Raises
    ------
    ValueError
        If both target_shape and target_voxel are provided.
    """

    step_key = 'I'
    accepts_mask = False

    def __init__(self, target_shape = None, target_voxel = None, interpolator_sitk = sitk.sitkBSpline3):
        self.target_shape = target_shape
        self.target_voxel = target_voxel
        self.interpolator_sitk = interpolator_sitk

        # Only one of the two parameters can be provided
        if target_shape is not None and target_voxel is not None:
            raise ValueError('Only one of target_shape and target_voxel can be provided')

    def get_parameters(self):
        return {
            'target_shape': self.target_shape,
            'target_voxel': self.target_voxel,
        }

    def _resample_volume_to_desired_voxel_size(self, volume, new_spacing, interpolator = sitk.sitkLinear):
        original_spacing = volume.GetSpacing()
        original_size = volume.GetSize()
        new_size = [int(round(osz*ospc/nspc)) for osz,ospc,nspc in zip(original_size, original_spacing, new_spacing)]
        return sitk.Resample(volume, new_size, sitk.Transform(), interpolator,
                            volume.GetOrigin(), new_spacing, volume.GetDirection(), 0,
                            volume.GetPixelID())

    def _resample_volume_to_desired_matrix_size(self, volume, new_size, interpolator = sitk.sitkLinear):
        original_spacing = volume.GetSpacing()
        original_size = volume.GetSize()
        new_spacing = [ospc*osz/nsz for ospc, osz, nsz in zip(original_spacing, original_size, new_size)]
        return sitk.Resample(volume, new_size, sitk.Transform(), interpolator,
                            volume.GetOrigin(), new_spacing, volume.GetDirection(), 0,
                            volume.GetPixelID())

    def apply(self, in_path, output_dir):
        """
        Perform the interpolation.

        Parameters
        ----------
        in_path : str
            The path to the input image.
        output_dir : str
            The output directory.

        Returns
        -------
        str
            The path to the interpolated image.
        """
        if os.path.isdir(in_path):
            raise ValueError('ResizeVolume does not support directories')
        
        img        = sitk.ReadImage(in_path)
        input_shape = img.GetSize()

        # Check if the img is 4D
        if len(input_shape) > 4:
            raise ValueError('ResizeVolume does not support more than 4D images')

        elif len(input_shape) == 4:
                
                new_img_list = []
                for i in range(input_shape[-1]):
                    img_slice = img[:, :, :, i]

                    if self.target_shape is not None:
                        new_img_slice = self._resample_volume_to_desired_matrix_size(img_slice, self.target_shape, self.interpolator_sitk)
                    elif self.target_voxel is not None:
                        new_img_slice = self._resample_volume_to_desired_voxel_size(img, self.target_voxel, self.interpolator_sitk)
                    
                    new_img_list.append(new_img_slice)
                new_img = sitk.JoinSeries(new_img_list)
            
        else:
            if self.target_shape is not None:
                new_img = self._resample_volume_to_desired_matrix_size(img, self.target_shape, self.interpolator_sitk)
            elif self.target_voxel is not None:
                new_img = self._resample_volume_to_desired_voxel_size(img, self.target_voxel, self.interpolator_sitk)
            
        # Save the interpolated image
        output_file = self.get_output_name(in_path, output_dir)
        sitk.WriteImage(new_img, output_file)
        return output_file
    
class ResampleVolume2Reference(Preprocess):
    '''
    RegridVolume2Reference is a class that resamples an image to match the size and spacing of a reference image
    using SimpleITK's Resample function.

    Parameters
    ----------
    ref_volume_path : str
        The path to the reference image.
    interpolator : sitk interpolator, optional
        The interpolator to use for resampling. Default is sitk.sitkBSpline3.
    '''
    step_key = 'R'
    accepts_mask = False

    def __init__(self, ref_volume_path, interpolator = sitk.sitkBSpline3):
        self.ref_volume_path = ref_volume_path
        self.interpolator_sitk = interpolator

    def get_parameters(self):
        return {
            'reference_volume': self.ref_volume_path,
            'interpolator': self.interpolator_sitk
        }

    def apply(self, in_path, output_dir):
        """
        Perform the interpolation.

        Parameters
        ----------
        in_path : str
            The path to the input image.
        output_dir : str
            The output directory.

        Returns
        -------
        str
            The path to the interpolated image.
        """
        if os.path.isdir(in_path):
            raise ValueError('ResizeVolume does not support directories')
        
        img        = sitk.ReadImage(in_path)
        ref_img    = sitk.ReadImage(self.ref_volume_path)

        # If dims > 3, remove the last dim
        if len(ref_img.GetSize()) == 4:
            ref_img = ref_img[:, :, :, 0]
            print('4D reference image detected. Only the first volume will be used for resampling.')
        elif len(ref_img.GetSize()) > 4:
            raise ValueError('ResizeVolume does not support more than 4D reference images')

        if len(img.GetSize()) == 4:
            new_img_list = []
            for i in range(img.GetSize()[-1]):
                img_slice = img[:, :, :, i]
                new_img_slice = sitk.Resample(img_slice,
                                              ref_img,
                                              sitk.Transform(),
                                              self.interpolator_sitk)
                
                new_img_list.append(new_img_slice)

            new_img = sitk.JoinSeries(new_img_list)
        else:
            # If the img is not 4D, resample it to the reference image size
            # and spacing
            new_img = sitk.Resample(img,
                                    ref_img,
                                    sitk.Transform(),
                                    self.interpolator_sitk)

        # Save the interpolated image
        output_file = self.get_output_name(in_path, output_dir)
        sitk.WriteImage(new_img, output_file)
        return output_file
    
def apodize_tukeywindow(data, alpha=0.25, dimensionality=3):
    """
    Apodize 3D data using a Tukey window.

    Parameters
    ----------
    data : ndarray
        The input data.
    alpha : float, optional
        The alpha parameter of the Tukey window. If alpha=0, the Tukey window is equivalent to a rectangular window.
        If alpha=1, the Tukey window is equivalent to a Hann window.
    dimensionality : int, optional
        The dimensionality of the data. If the data has more dimensions than the specified dimensionality, the window
        is broadcasted to the remaining dimensions.

    Returns
    -------
    ndarray
        The apodized data.
    """
    
    if dimensionality == 3:
        win1 = tukey(data.shape[0], alpha)
        win2 = tukey(data.shape[1], alpha)
        win3 = tukey(data.shape[2], alpha)
        win = win1[:, None, None] * win2[None, :, None] * win3[None, None, :]
    elif dimensionality == 2:
        win1 = tukey(data.shape[0], alpha)
        win2 = tukey(data.shape[1], alpha)
        win = win1[:, None] * win2[None, :]

    # If the dimensions of the data are larger than dimensionality, 
    # the window is broadcasted to the remaining dimensions
    if data.ndim > dimensionality:
        for i in range(dimensionality, data.ndim):
            win = win[..., None]

    return data * win

def apodize_generalgaussian(data, p=6, sig=50, dimensionality=3):
    """
    Apodize data using a General Gaussian window.

    Parameters
    ----------
    data : ndarray
        The input data.
    p : float, optional
        The p parameter of the General Gaussian window. The larger the value of p, the sharper the transition between
        the pass-band and the stop-band.
    sig : float, optional
        The sig parameter of the General Gaussian window. The larger the value of sig, the wider the pass-band.
    dimensionality : int, optional
        The dimensionality of the data. If the data has more dimensions than the specified dimensionality, the window
        is broadcasted to the remaining dimensions.

    Returns
    -------
    ndarray
        The apodized data.
    """
    if dimensionality == 3:
        win1 = general_gaussian(data.shape[0], p, sig)
        win2 = general_gaussian(data.shape[1], p, sig)
        win3 = general_gaussian(data.shape[2], p, sig)
        win = win1[:, None, None] * win2[None, :, None] * win3[None, None, :]
    elif dimensionality == 2:
        win1 = general_gaussian(data.shape[0], p, sig)
        win2 = general_gaussian(data.shape[1], p, sig)
        win = win1[:, None] * win2[None, :]

    if data.ndim > dimensionality:
        for i in range(dimensionality, data.ndim):
            win = win[..., None]

    return data * win