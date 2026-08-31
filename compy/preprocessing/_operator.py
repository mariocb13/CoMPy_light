import copy
import os

import numpy as np
import nibabel as nib
import SimpleITK as sitk
from skimage.measure import block_reduce

from ..utils import dict_to_filename, filename_to_dict
from ._preprocessing import Preprocess
from ._registration import resample_image_sitk

class Divide(Preprocess):
    '''
    Divide a volume by another volume. This is useful to divide a volume by a
    bias field.

    Parameters
    ----------
    denominator_path : str
        Path to the denominator volume.
    resample : bool, optional
        If true, it resamples the denominator volume to the numerator volume physical grid. The default is False.
    '''

    step_key = 'D'
    accepts_mask = False

    def __init__(self, denominator_path, resample = False, resample_interpolator=sitk.sitkNearestNeighbor):
        self.denominator_path = denominator_path
        self.resample = resample
        self.resample_interpolator = resample_interpolator

    def get_parameters(self):
        return copy.deepcopy(self.__dict__)
    
    def apply(self, in_path, output_dir):

        if os.path.isdir(in_path):
            raise IsADirectoryError
        
        if self.resample:
            vol = sitk.ReadImage(in_path)
            vol_denominator = resample_image_sitk(self.denominator_path, vol.GetSize(), vol.GetOrigin(), vol.GetSpacing(), vol.GetDirection(),
                                           interpolator=self.resample_interpolator)
        else:
            vol = sitk.ReadImage(in_path)
            vol_denominator = sitk.ReadImage(self.denominator_path)

        num = sitk.GetArrayFromImage(vol)
        den = sitk.GetArrayFromImage(vol_denominator)
        out_vol = np.divide(num, den, out=np.zeros_like(num), where=den!=0)

        # Invert the dims order to match the nibabel
        out_vol = np.moveaxis(out_vol, np.arange(len(out_vol.shape))[::-1], np.arange(len(out_vol.shape)))

        proxy = nib.load(in_path)
        output_file = self.get_output_name(in_path, output_dir)
        nib.save(nib.Nifti1Image(out_vol, proxy.affine), output_file)

        return output_file

class Multiply(Preprocess):
    step_key = 'M'
    accepts_mask = False

    def __init__(self, multiplier_path, resample = False, resample_interpolator=sitk.sitkNearestNeighbor):
        self.multiply_path = multiplier_path
        self.resample = resample
        self.resample_interpolator = resample_interpolator

    def get_parameters(self):
        return copy.deepcopy(self.__dict__)
    
    def apply(self, in_path, output_dir):

        if os.path.isdir(in_path):
            raise IsADirectoryError
        
        if self.resample:
            vol = sitk.ReadImage(in_path)
            vol_fact = resample_image_sitk(self.multiply_path, vol.GetSize(), vol.GetOrigin(), vol.GetSpacing(), vol.GetDirection(),
                                           interpolator=self.resample_interpolator)
        else:
            vol = sitk.ReadImage(in_path)
            vol_fact = sitk.ReadImage(self.multiply_path)

        factor1 = sitk.GetArrayFromImage(vol)
        factor2 = sitk.GetArrayFromImage(vol_fact)

        # if number of dimensions of factor2 is less than factor1, expand factor2
        while len(factor2.shape) < len(factor1.shape):
            factor2 = np.expand_dims(factor2, axis=0)

        out_vol = np.multiply(factor1, factor2)
        # Invert the dims order to match the nibabel
        out_vol = np.moveaxis(out_vol, np.arange(len(out_vol.shape))[::-1], np.arange(len(out_vol.shape)))

        proxy = nib.load(in_path)
        output_file = self.get_output_name(in_path, output_dir)
        nib.save(nib.Nifti1Image(out_vol, proxy.affine), output_file)
        return output_file

class Average(Preprocess):
    '''
    Make the average of a volume along a given axis.

    Parameters
    ----------
    axis : int, optional
        Axis along which the average is computed. The default is -1.
    **kwargs : TYPE
        Possible arguments for np.mean.
    '''

    step_key = 'A'
    accepts_mask = False

    def __init__(self, axis=-1, **kwargs):
        self.axis = axis
        self.kwargs = kwargs

    def get_parameters(self):
        return copy.deepcopy(self.__dict__)
    
    def apply(self, in_path, output_dir):
        if os.path.isdir(in_path):
            raise IsADirectoryError

        proxy = nib.load(in_path)
        data = np.asarray(proxy.dataobj)
        data_averaged = np.mean(data, axis=self.axis, **self.kwargs)

        output_file = self.get_output_name(in_path, output_dir)
        nib.save(nib.Nifti1Image(data_averaged, proxy.affine), output_file)
        return output_file

class AccumulativeAverage(Preprocess):
    '''
    Special case of Average where the average is computed accumulatively. 
    It is, the first volume represents a single volume, the second volume
    represents the average of the first 2 volumes is computed, then the 
    average of the first 3 volumes, etc.

    Parameters
    ----------
    axis : int, optional
        Axis along which the average is computed. The default is -1.
    '''

    step_key = 'Ac'
    accepts_mask = False

    def __init__(self, axis=-1):
        self.axis = axis

    def get_parameters(self):
        return copy.deepcopy(self.__dict__)
    
    def apply(self, in_path, output_dir):
        if os.path.isdir(in_path):
            raise IsADirectoryError

        proxy = nib.load(in_path)
        data = np.asarray(proxy.dataobj)

        sh = data.shape
        

        data_tmp = data.copy()
        data_tmp = np.swapaxes(data_tmp, 0, self.axis)
        data_acc_average = np.zeros(data_tmp.shape, dtype=data_tmp.dtype)

        data_acc_average[0, ...] = data_tmp[0, ...]
        for i in range(1, sh[self.axis]):
            data_acc_average[i, ...] += data_acc_average[i-1, ...]
            data_acc_average[i, ...] += data_tmp[i, ...]
        for i in range(1, sh[self.axis]):
            data_acc_average[i, ...] /= i+1

        data_acc_average = np.swapaxes(data_acc_average, 0, self.axis)

        output_file = self.get_output_name(in_path, output_dir)
        nib.save(nib.Nifti1Image(data_acc_average, proxy.affine), output_file)
        return output_file

class AverageihMT(Preprocess):
    '''
    Make the average of a volume for bruker-ihMT data along a given axis.
    This data has N  M0 volumes, followed by M blocks with 4 volumes each. 

    The first N volumes are averaged, then the blocks are averaged so we get
    a single block with 4 volumes.

    Parameters
    ----------
    n_m0 : int
        Number of M0 volumes.
    axis : int, optional
        Axis along which the average is computed. The default is -1.
    **kwargs : TYPE
        Possible arguments for np.mean.
    '''

    step_key = 'A'
    accepts_mask = False

    def __init__(self, n_m0, **kwargs):
        self.n_m0 = n_m0
        self.kwargs = kwargs

    def get_parameters(self):
        return copy.deepcopy(self.__dict__)
    
    def apply(self, in_path, output_dir):
        if os.path.isdir(in_path):
            raise IsADirectoryError

        proxy = nib.load(in_path)
        data = np.asarray(proxy.dataobj)

        data_m0 = data[..., :self.n_m0]
        data_blocks = data[..., self.n_m0:]
        data_blocks = data_blocks.reshape(data_blocks.shape[:-1] + (-1, 4))

        data_m0_averaged = np.mean(data_m0, axis=-1, keepdims=True)
        data_blocks_averaged = np.mean(data_blocks, axis=-2)
        data_averaged = np.concatenate([data_m0_averaged, data_blocks_averaged], axis=-1)

        output_file = self.get_output_name(in_path, output_dir)
        nib.save(nib.Nifti1Image(data_averaged, proxy.affine), output_file)
        return output_file
    
class Magnitude(Preprocess):
    '''
    Compute the magnitude of a complex image.
    '''
    step_key = 'M'
    accepts_mask = False
    
    def __init__(self):
        pass
    
    def get_parameters(self):
        return copy.deepcopy(self.__dict__)
    
    def get_output_name(self, fname, output_dir):
        '''  Remove the entity 'desc-complex' from the input file name if it exists.'''
        dict_key, suffix_list = filename_to_dict(fname)

        if 'desc' in list(dict_key.keys()):
            dict_key['desc'] = dict_key['desc'].replace('complex', '')
            if dict_key['desc'] == '': del dict_key['desc']

        if self.step_key != '':
            if 'desc' in list(dict_key.keys()):
                dict_key["desc"] = dict_key["desc"] + self.step_key
            else:
                dict_key["desc"] = self.step_key
            
        output_name = dict_to_filename(dict_key, suffix_list)
        return os.path.join(output_dir, output_name + '.nii.gz')
        
    def apply(self, in_path, output_dir):
        '''  This function applies the magnitude operation to the input (complex) file. '''
        if os.path.isdir(in_path):
            raise IsADirectoryError

        proxy = nib.load(in_path)
        # hdr = proxy.header
        data = np.asarray(proxy.dataobj)
        # Check if data is complex
        if not np.iscomplexobj(data):
            print('Warning: The input file is not complex!!!')
        magnitude_data = np.abs(data)

        output_file = self.get_output_name(in_path, output_dir)
        # hdr.set_data_dtype(magnitude_data.dtype)
        nib.save(nib.Nifti1Image(magnitude_data, proxy.affine), output_file)
        return output_file
    
class Lambda(Preprocess):
    """ Class that allows to apply a Lambda function to a data file """
    step_key = 'L'
    accepts_mask = False

    def __init__(self, lambda_fun):
        self.lambda_fun = lambda_fun

    def get_parameters(self):
        return {'lambda_fun': self.lambda_fun.__name__}
    
    def apply(self, in_path, output_dir):
        if os.path.isdir(in_path):
            raise IsADirectoryError

        proxy = nib.load(in_path)
        data = np.asarray(proxy.dataobj)

        data_processed = self.lambda_fun(data)
        output_name = self.get_output_name(in_path, output_dir)
        nib.save(nib.Nifti1Image(data_processed, proxy.affine), output_name)
        return output_name

class ExpandAxis(Preprocess):
    '''
    Expand a volume along a given axis.

    Parameters
    ----------
    axis : int, optional
        Axis along which the expansion is computed. The default is -1.
    axis_label : str, optional
        The axis label for the new axis. The default is 'NR'.
    **kwargs : TYPE
        Possible arguments for np.expand_dims.
    '''

    step_key = 'Ex'
    accepts_mask = False

    def __init__(self, axis=-1, axis_label='NR', **kwargs):
        self.axis = axis
        self.axis_label = axis_label
        self.kwargs = kwargs

    def get_parameters(self):
        return copy.deepcopy(self.__dict__)

    def _get_output_name(self, fname_example, output_dir):
        dict_key, suffix_list = filename_to_dict(fname_example)
        output_name = dict_to_filename(dict_key, suffix_list)
        return os.path.join(output_dir, output_name)

    def apply(self, in_path, output_dir):
        if os.path.isdir(in_path):
            raise IsADirectoryError

        proxy = nib.load(in_path)
        data = np.asarray(proxy.dataobj)
        data_expanded = np.expand_dims(data, axis=self.axis, **self.kwargs)

        output_name = self._get_output_name(in_path, output_dir) + '.nii.gz'
        nib.save(nib.Nifti1Image(data_expanded, proxy.affine), output_name)

        return output_name 
    
class Pooling(Preprocess):
    '''
    Pooling operation to reduce the size of the image.

    Parameters
    ----------
    block_size : list
        Size of the block to pool.
    func : function
        Function to apply to the block. The default is np.mean.
    cval : int, optional
        Value to fill the border. The default is 0.
    func_kwargs : dict, optional
        Arguments for the function. The default is {}.
    '''

    step_key = 'P'
    accepts_mask = False

    def __init__(self, block_size, func=np.mean, cval=0, func_kwargs={}):
        self.block_size = tuple(block_size)
        self.func = func
        self.cval = cval
        self.func_kwargs = func_kwargs

    def get_parameters(self):
        block_size = list(self.block_size)
        return {
            'block_size': block_size,
            'func': self.func.__name__,
            'cval': self.cval,
            'func_kwargs': self.func_kwargs
        }

    def apply(self, in_path, output_dir):
        if os.path.isdir(in_path):
            raise IsADirectoryError

        proxy = nib.load(in_path)
        data = np.asarray(proxy.dataobj)
        data_pooled = block_reduce(data, self.block_size, func=self.func, cval=self.cval, func_kwargs = self.func_kwargs)

        # Get a proxy with the same dimensions as the output
        affine = proxy.affine
        input_shape = np.array(data.shape)
        target_shape = np.array(data_pooled.shape)
        zooms = proxy.header.get_zooms()
        zooms = np.array(zooms) * (input_shape / target_shape) # The size of voxels of the output affine
        new_affine = nib.affines.rescale_affine(affine, input_shape, zooms, target_shape)

        output_file = self.get_output_name(in_path, output_dir)
        nib.save(nib.Nifti1Image(data_pooled, new_affine), output_file)
        return output_file