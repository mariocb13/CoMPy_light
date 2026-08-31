import copy
import json
import os

import numpy as np
import pandas as pd
import nibabel as nib

from ..utils import rm_extension
from ._preprocessing import Preprocess

class Degibbs(Preprocess):
    '''
    Remove Gibbs ringing artifacts with the MRtrix3 command "mrdegibbs".
    If the input is complex, it applies the degibbs to the real and imaginary
    parts separately.

    Input data should have 3 spatial dimensions!
    '''

    step_key = 'G'
    accepts_mask = False
    
    def get_parameters(self):
        params = {'PE_dir': self.PE_dir, 'axesstr': self.axesstr}
        return params
    
    def __init__(self, PE_dir = None, SE_dir = None, mode = '2d'):
        '''
        Parameters
        ----------
        PE_dir : str
            Phase encoding direction. It may be input in the metadata file in the
            apply method. If not, it assumes PE_dir = 'j'.
        SE_dir : str
            Slice encoding direction. It may be input in the metadata file in the
            apply method. If not, it assumes SE_dir = 'k'.
        mode : str
            Mode to apply the degibbs according mrtrix documentation.
            Options: '2d', '3d'. Default: '2d'

        Attributes
        ----------
        PE_dir : str
            Phase encoding direction.
        SE_dir : str
            Slice encoding direction.
        mode : str
            Mode to apply the degibbs according mrtrix documentation.
            Options: '2d', '3d'. Default: '2d'
        axesstr : str
            Axes to apply the degibbs according mrtrix documentation.
        
        Notes
        --------
        For use mode = '3d', you need to install the mrtrix3 dev branch.
        https://github.com/MRtrix3/mrtrix3/tree/dev

        13/02/2024
        '''

        self.PE_dir = PE_dir
        self.SE_dir = SE_dir
        self.mode = mode.lower()

        if self.mode not in ['2d', '3d']:
            raise ValueError('mode must be "2d" or "3d"')
        
        if self.mode == '3d':
            print('Warning: For using the 3d mode, you need to install the mrtrix3 dev branch. Otherwise, use the 2d mode.')

    def read_phase_encoding_direction(self, fmetadata):
        if fmetadata.endswith('.pkl'):
            df = pd.read_pickle(fmetadata)
        elif fmetadata.endswith('.csv'):
            df = pd.read_csv(fmetadata)
        elif fmetadata.endswith('.json'):
            with open(fmetadata) as json_data:
                metadata = json.load(json_data)
                df = pd.json_normalize(metadata)
                                
        fields = df.columns.values.tolist()
        if 'PhaseEncodingAxis' in fields:
            PE_dir = df['PhaseEncodingAxis'][0] 
        elif 'PhaseEncodingDirection' in fields:
            PE_dir = df['PhaseEncodingDirection'][0]
        else:
            PE_dir = 'j'

        return PE_dir
    
    def read_slice_encoding_direction(self, fmetadata):

        if fmetadata.endswith('.pkl'):
            df = pd.read_pickle(fmetadata)
        elif fmetadata.endswith('.csv'):
            df = pd.read_csv(fmetadata)
        elif fmetadata.endswith('.json'):
            with open(fmetadata) as json_data:
                metadata = json.load(json_data)
                df = pd.json_normalize(metadata)

        fields = df.columns.values.tolist()
        if 'SliceEncodingDirection' in fields:
            SE_dir = df['SliceEncodingDirection'][0]
        else:
            SE_dir = 'k'
        return SE_dir

    def set_phase_encoding_direction(self, fmetadata = None):
        
        if not self.PE_dir and self.mode == '2d':
            if fmetadata:
                self.PE_dir = self.read_phase_encoding_direction(fmetadata)
            else:
                self.PE_dir = 'j'
                print('Warning: Using default phase encoding direction: j')

        if not self.SE_dir and self.mode == '2d':
            if fmetadata:
                self.SE_dir = self.read_slice_encoding_direction(fmetadata)
            else:
                self.SE_dir = 'k'
                print('Warning: Using default slice encoding direction: k')


        if self.SE_dir in ['i', 'i-']:
            axesstr = '1,2'
        elif self.SE_dir in ['j', 'j-']:
            axesstr = '0,2'
        elif self.SE_dir in ['k', 'k-']:
            axesstr = '0,1'
        else: # 2D case
            axesstr = '0,1'

        if self.PE_dir in ['i', 'i-']:
            # the 0 axis is the phase encoding direction and goes the last
            axesstr =axesstr.replace('0', '').replace(',', '')
            axesstr = axesstr + ',0'
        elif self.PE_dir in ['j', 'j-']:
            # the 1 axis is the phase encoding direction and goes the last
            axesstr =axesstr.replace('1', '').replace(',', '')
            axesstr = axesstr + ',1'
        elif self.PE_dir in ['k', 'k-']:
            # the 2 axis is the phase encoding direction and goes the last
            axesstr =axesstr.replace('2', '').replace(',', '')
            axesstr = axesstr + ',2'
        else:
            axesstr = '0,1'

        self.axesstr = axesstr

    def apply_to_complex_data(self, in_path, output_dir, nthreads, dtype_mrdeggibs = 'Float64'):

        sh = nib.load(in_path).shape

        # Apply to real and imaginary parts separately
        output_file = self.get_output_name(in_path, output_dir)

        proxy = nib.load(in_path)
        header = proxy.header
        header_copy = copy.deepcopy(header)
        data = np.asarray(proxy.dataobj)
        data = np.reshape(data, np.r_[sh[:3], -1]) # reshape to 4D

        # Save real part
        input_file_tmp = rm_extension(in_path) + '_real_tmp.nii.gz'
        output_file_tmp = rm_extension(output_file) + '_real_tmp.nii.gz'
        data_real = np.real(data)
        header_copy.set_data_dtype(data_real.dtype)
        nib.save(nib.Nifti1Image(data_real, proxy.affine, header_copy), input_file_tmp)

        if self.mode == '3d':
            os.system(f"mrdegibbs -nthreads {nthreads} -datatype {dtype_mrdeggibs} -force -mode {self.mode} {input_file_tmp} {output_file_tmp}")
        else:
            os.system(f"mrdegibbs -nthreads {nthreads} -datatype {dtype_mrdeggibs} -force -axes {self.axesstr} {input_file_tmp} {output_file_tmp}")

        real_degibbs = np.asanyarray(nib.load(output_file_tmp).dataobj)

        # Remove temporary files
        os.remove(input_file_tmp)
        os.remove(output_file_tmp)

        # Save imaginary part
        input_file_tmp = rm_extension(in_path) + '_imag_tmp.nii.gz'
        output_file_tmp = rm_extension(output_file) + '_imag_tmp.nii.gz'
        data_imag = np.imag(data)
        nib.save(nib.Nifti1Image(data_imag, proxy.affine, header_copy), input_file_tmp)

        if self.mode == '3d':
            os.system(f"mrdegibbs -nthreads {nthreads} -datatype {dtype_mrdeggibs} -force -mode {self.mode} {input_file_tmp} {output_file_tmp}")
        else:
            os.system(f"mrdegibbs -nthreads {nthreads} -datatype {dtype_mrdeggibs} -force -axes {self.axesstr} {input_file_tmp} {output_file_tmp}")
        
        imag_degibbs = np.asanyarray(nib.load(output_file_tmp).dataobj)

        # Save complex data
        data_degibbs = real_degibbs + 1j*imag_degibbs
        data_degibbs = np.reshape(data_degibbs, sh) # reshape to original shape
        nib.save(nib.Nifti1Image(data_degibbs, proxy.affine, proxy.header), output_file)

        # Remove temporary files
        os.remove(input_file_tmp)
        os.remove(output_file_tmp)

    def apply_to_real_data(self, in_path, output_dir, nthreads, dtype_mrdeggibs = 'Float64'):
        output_file = self.get_output_name(in_path, output_dir)
        sh = nib.load(in_path).shape

        if len(sh) > 4:
            proxy = nib.load(in_path)
            header = proxy.header
            data = np.asarray(proxy.dataobj)
            data = np.reshape(data, np.r_[sh[:3], -1]) # reshape to 4D
            # Save tmp file
            input_file_tmp = rm_extension(in_path) + '_tmp.nii.gz'
            output_file_tmp = rm_extension(output_file) + '_tmp.nii.gz'

            nib.save(nib.Nifti1Image(data, proxy.affine, header), input_file_tmp)
        else:
            input_file_tmp = in_path
            output_file_tmp = output_file

        if self.mode == '3d':
            os.system(f"mrdegibbs -nthreads {nthreads} -datatype {dtype_mrdeggibs} -force -mode {self.mode} {input_file_tmp} {output_file_tmp}")
        else:
            os.system(f"mrdegibbs -nthreads {nthreads} -datatype {dtype_mrdeggibs} -force -axes {self.axesstr} {input_file_tmp} {output_file_tmp}")

        if len(sh) > 4:
            # Save degibbs data
            data_degibbs = np.asanyarray(nib.load(output_file_tmp).dataobj)
            data_degibbs = np.reshape(data_degibbs, sh) # reshape to original shape
            nib.save(nib.Nifti1Image(data_degibbs, proxy.affine, proxy.header), output_file)

    def apply(self, in_path, output_dir, fmetadata = None, nthreads = 10):
        '''
        Run the method

        Parameters
        ----------
        in_path : str
            Input file
        output_dir : str
            Output directory
        fmetadata : str
            File path to the metadata file. If PE_flag is True, it is ignored.
            If fmetadata is None and PE_flag is False, it uses the default.
            Default: None.
            
        Returns
        -------
        output_file : str
            File path to the output file
        '''
        if os.path.isdir(in_path):
            raise IsADirectoryError

        if fmetadata:
            self.set_phase_encoding_direction(fmetadata)

        output_file = self.get_output_name(in_path, output_dir)
        
        # Get input datatype
        proxy = nib.load(in_path)
        dtype = proxy.header.get_data_dtype()
        if dtype in ['complex32', 'complex64', 'complex128']:
            self.apply_to_complex_data(in_path, output_dir, nthreads)
        else:
            self.apply_to_real_data(in_path, output_dir, nthreads)
        
        return output_file