""" Stack and unstack files. This is useful for example to stack the real and imaginary parts of a complex image. 
    It differs from a simple concatenation because it also generates a json file with the metadata of the collection.

    Steps that modify the dimensionality of the data should inherit from this class.
    
    The following classes are defined:
          Stack classes
        ------------------
        - Stack: Stack the files in a directory according to a given label and entity link.
        - ComplexStack: Join the Real and Imaginary parts of a complex image into a single complex image.
        - DWIStack: Equal to Stack, but it also concatenate the bval and bvec files.
        - ExpandAxis: Expand a volume along a given axis.

          Unstack classes
        --------------------
        - RemoveB0s: Remove the b0s from a DWI dataset.
"""

import glob
import json
import os
import copy
import shutil
import re
import warnings

import numpy as np
import nibabel as nib
import itk

from ..bids.io import concatenate_json_files_to_df, generate_derivates_json
from ..utils import (group_filenames_by_collection,
                    filename_to_dict,
                    dict_to_filename,
                    stack_nifti_files,
                    concatenate_nifti_files,
                    create_folder_with_timestamp, 
                    DEFAULT)

class Stack():
    '''
    Stack the files in a directory according to a given label and entity link.
    The output stack has the dimensionality + 1 of the input files.
    It also generates a json file with the metadata of the collection.
    
    Parameters
    ----------
    label : str
        The label of the files to be stacked. E.g. 'MESE'
    entity_links : str or list of str
        The entities that will be linked into a single file. E.g. ['echo', 'inv']
    sidecar_entity : str or list of str
        The name in the json sidecar of the parameter that is being linked.
        It will be used to generate the sidecar json file. E.g. 'EchoTime'
    concatenate : bool
        If True, it will concatenate the files along the last axis. If False, it will stack in a new dimension.
        Default is False.
    '''
    
    def __init__(self, label, entity_links, sidecar_entity = "", concatenate = False):
        self.label = label
        if isinstance(entity_links, str):
            entity_links = [entity_links]
        self.entity_links = entity_links

        if 'part' in self.entity_links and not isinstance(self, ComplexStack):
            print('Warning: You may want to use ComplexStack instead of Stack to stack Real and Imaginary parts.')

        if isinstance(sidecar_entity, str):
            sidecar_entity = [sidecar_entity]
        self.sidecar_entity = sidecar_entity

        self.concatenate = concatenate
        
    def get_parameters(self):
        return copy.deepcopy(self.__dict__)
    
    def _get_output_name(self, fname_example, output_dir):
        dict_key, suffix_list = filename_to_dict(fname_example)
        for entity_link in self.entity_links:
            try:
                del dict_key[entity_link]
            except:
                pass
        output_name = dict_to_filename(dict_key, suffix_list)
        return os.path.join(output_dir, output_name)
        
    def _write_json_sidecar(self, sources, output_name, warning_printed = False):
        df = concatenate_json_files_to_df(sources)
        
        # Get columns name that are constant
        columns_constant = df.loc[:, (df == df.iloc[0]).all()].columns
        dict_constant = df.loc[0, columns_constant].to_dict()
        
        # Get columns name that are variable
        columns_var = df.loc[:, (df != df.iloc[0]).any()].columns
        dict_var = df.loc[:, columns_var].to_dict(orient = 'list')
        
        try:
            dict_var_new = {key: dict_var[key] for key in self.sidecar_entity}
        except: # If the sidecar entity is not variable in the json files
            if self.sidecar_entity != [""]: # If the sidecar entity is not empty (i.e., this happens on purpose) and this happens, print a warning
                print('Warning: The sidecar entity is not variable in the json files that you are trying to stack')

            dict_var_new = {key: dict_var[key] for key in self.sidecar_entity if key in dict_var.keys()}
        
        if self.sidecar_entity != [""]: # If the sidecar entity is not empty (i.e., this happens on purpose), print the warnings
            if sorted(dict_var.keys()) != sorted(self.sidecar_entity):   
                if not warning_printed:            
                    if len(dict_var.keys()) > len(self.sidecar_entity):
                        warnings.warn('Some variable entities in the json are not used as input')
                    elif len(dict_var.keys()) < len(self.sidecar_entity):
                        warnings.warn('Some input sidecar entities are not present in the json files')
                    else:
                        warnings.warn('The variable entities in the json are not the same as the input')
                warning_printed = True
            
        if 'AxisLabels' in dict_constant.keys():
            for entity_link in self.entity_links:
                if entity_link == 'part':
                    continue
                if entity_link in DEFAULT.bids2remmiLabels.keys():
                    dict_constant['AxisLabels'].append(DEFAULT.bids2remmiLabels[entity_link])

        generate_derivates_json(sources, parameters_constant = dict_constant,
                                parameters_vary = dict_var_new, output_name = output_name)
        return warning_printed
     
    def _copy_files_to_temp_dir(self, in_path, in_path_sidecar = None, output_dir = None, dwi_dataset = False):
        ''' Assumes all the files are in the same directory'''
        if output_dir is None:
            output_dir = os.path.basename(in_path[0])
            
        tmp_dir = create_folder_with_timestamp(output_dir) # Tmp dir 

        if in_path_sidecar:
            for f_nifti, f_sidecar in zip(in_path, in_path_sidecar): # They are in the same order
                out = shutil.move(f_nifti, tmp_dir)
                shutil.move(f_sidecar, out.replace('.nii.gz', '.json'))
                if dwi_dataset:
                    shutil.move(f_sidecar.replace('.json', '.bval'), tmp_dir)
                    shutil.move(f_sidecar.replace('.json', '.bvec'), tmp_dir)
        else:
            for f in in_path:
                shutil.move(f, tmp_dir)
                if os.path.isfile(f.replace('.nii.gz', '.json')):
                    shutil.move(f.replace('.nii.gz', '.json'), tmp_dir)

        return tmp_dir

    def _concatenate_bval_bvec(self, collection_nifti, output_name):
        ''' By default, it takes the first bval and bvec file and copy them in the output directory'''
        collection_bval = [f.replace('.nii.gz', '.bval') for f in collection_nifti]
        collection_bvec = [f.replace('.nii.gz', '.bvec') for f in collection_nifti]

        shutil.copy(collection_bval[0], output_name + '.bval')
        shutil.copy(collection_bvec[0], output_name + '.bvec')

    def apply(self, in_path, output_dir, in_path_sidecar = None, dwi_dataset = False):
        '''
        Parameters
        ----------
        in_path :  str or list of str
            The directory containing the files to be stacked.
            If it is a file or a list of files, it will create a temporary directory and copy the files there.
        output_dir : str
            Output directory
        in_path_sidecar : str or list of str, optional
            The directory containing the json sidecar files to be stacked.
            If it is a file or a list of files, it will create a temporary directory and copy the files there.
            The default is None.
        dwi_dataset : bool, optional
            If True, it will concatenate the bval and bvec files. The default is False.

        Returns
        -------
        output_files : list of str
            List of the output files
        output_json : list of str
            List of the output json files
        '''

        # If in_path is a file or a list of files, create a temporary directory and copy the files there
        if isinstance(in_path, str):
            if os.path.isfile(in_path):
                print('Warning: You are trying to stack a single file')
                in_path = [in_path]
                in_path = self._copy_files_to_temp_dir(in_path, None, output_dir = output_dir, dwi_dataset = dwi_dataset)
        elif isinstance(in_path, list):
                in_path = self._copy_files_to_temp_dir(in_path, in_path_sidecar, output_dir, dwi_dataset)

        collections = group_filenames_by_collection(in_path, self.label, self.entity_links, ext= '.nii.gz')
        output_files = []
        output_json = []
        warning_printed = False
        for collection in collections:
            output_name = self._get_output_name(collection[0], output_dir)
            # Output nii.gz
            output_files.append(output_name + '.nii.gz')
            if not self.concatenate:
                stack_nifti_files(collection, output_name + '.nii.gz')
            else:
                concatenate_nifti_files(collection, output_name + '.nii.gz', axis = -1)
            
            # Output json
            collection_json = [f.replace('.nii.gz', '.json') for f in collection]
            output_json.append(output_name + '.json')
            warning_printed = self._write_json_sidecar(collection_json, output_name + '.json', warning_printed)
            
            if dwi_dataset:
                self._concatenate_bval_bvec(collection, output_name)

        return output_files, output_json
    
class ComplexStack(Stack):
    '''
    Join the Real and Imaginary parts of a complex image into a single complex image.
    It can also generate the magnitude image rather than the complex image.

    Parameters
    ----------
    label : str
        The label of the files to be stacked. E.g. 'MESE'
    method : str
        The output stack type. It can be 'complex' or 'magnitude'.
    include_desc : bool
        If True, the output file will have the entity 'desc-complex'.
        'desc-magnitude' is not included.
    '''

    def __init__(self, label, method, include_desc = False):
        super().__init__(label, entity_links = ['part'], sidecar_entity = "")
        self._method = method
        self._include_desc = include_desc

    def _get_output_name(self, fname_example, output_dir):
        dict_key, suffix_list = filename_to_dict(fname_example)
        for entity_link in self.entity_links:
            del dict_key[entity_link]

        if self._include_desc:
            if self._method == 'complex': # If the output is complex, add the entity 'desc-complex'
                dict_key['desc'] = 'complex'
            elif self._method == 'magnitude': # If the output is magnitude, do not add anything
                pass

        output_name = dict_to_filename(dict_key, suffix_list)
        return os.path.join(output_dir, output_name)
    
    def _get_output_name_non_complex_input(self, fname_example, output_dir):
        """Case when the input is NOT a complex image and the output is a magnitude image"""
        dict_key, suffix_list = filename_to_dict(fname_example)
        for entity_link in self.entity_links:
            if entity_link == 'part':
                continue
            del dict_key[entity_link]

        output_name = dict_to_filename(dict_key, suffix_list)
        return os.path.join(output_dir, output_name)
    
    def stack_as_complex(self, file):
        proxy = nib.load(file)
        hdr = proxy.header
        data = np.asarray(proxy.dataobj)
        complex_data = data[..., 0] + 1j * data[..., 1]
        complex_data = complex_data.astype(np.complex64)
        return complex_data, hdr

    def stack_as_magnitude(self, file):
        complex_data, hdr = self.stack_as_complex(file)
        magnitude_data = np.abs(complex_data)
        return magnitude_data, hdr

    def _get_part(self, fname):
        dict_key, _ = filename_to_dict(fname)
        return dict_key['part']
    
    def apply(self, in_path, output_dir, in_path_sidecar = None, dwi_dataset = False):
        '''
        Parameters
        ----------
        in_path :  str or list of str
            The directory containing the files to be stacked.
            If it is a file or a list of files, it will create a temporary directory and copy the files there.
        output_dir : str
            Output directory
        
        Returns
        -------
        output_files : list of str
            List of the output files
        output_json : list of str
            List of the output json files
        '''
        
        # If in_path is a file or a list of files, create a temporary directory and copy the files there
        if isinstance(in_path, str):
            if os.path.isfile(in_path):
                print('Warning: You are trying to stack a single file')
                in_path = [in_path]
                in_path = self._copy_files_to_temp_dir(in_path, output_dir=output_dir, dwi_dataset = dwi_dataset)
        elif isinstance(in_path, list):
                in_path = self._copy_files_to_temp_dir(in_path, in_path_sidecar, output_dir, dwi_dataset)

        collections = group_filenames_by_collection(in_path, self.label, self.entity_links, ext= '.nii.gz')
        output_files = []
        output_json = []
        for collection in collections:

            collection_complex_flag = True
            if 'part' in self.entity_links:
                try:
                    parts = [self._get_part(f) for f in collection]
                    idx_sort = np.argsort(parts)
                    collection = [collection[i] for i in idx_sort] # Sort the files by the part in alphabetical order
                    collection = collection[::-1] # First the real part, then the imaginary part

                    output_name = self._get_output_name(collection[0], output_dir)
                except:
                    collection_complex_flag = False # If the part is not present, it means that the input is not a complex image
                    output_name = self._get_output_name_non_complex_input(collection[0], output_dir)

            # Output nii.gz
            output_files.append(output_name + '.nii.gz')
            stack_nifti_files(collection, output_name + '_tmp.nii.gz') # The last dim is 2 (real and imaginary)
    
            if collection_complex_flag:
                if self._method == 'complex':
                    data, hdr = self.stack_as_complex(output_name + '_tmp.nii.gz')
                elif self._method == 'magnitude':
                    data, hdr = self.stack_as_magnitude(output_name + '_tmp.nii.gz')

                hdr.set_data_dtype(data.dtype) # Make sure correct data type is used
                nib.save(nib.Nifti1Image(data, None, hdr), output_name + '.nii.gz')
            else:
                shutil.move(output_name + '_tmp.nii.gz', output_name + '.nii.gz')

            # Output json
            collection_json = [f.replace('.nii.gz', '.json') for f in collection]
            if os.path.isfile(collection_json[0]): # If the json files exist
                output_json.append(output_name + '.json')
                self._write_json_sidecar(collection_json, output_name + '.json')
            
            # Output bval and bvec (if they exist)
            if dwi_dataset:
                self._concatenate_bval_bvec(collection, output_name)
            
        return output_files, output_json 

class DWIStack(Stack):
    '''
    Stack the files in a directory according to a given label and entity link.
    The output stack has the dimensionality + 1 of the input files.
    It also generates a json file with the metadata of the collection.

    Equal to Stack, but it also concatenate the bval and bvec files. 
    Rather than stack in a new dimension, it concatenates the files along the diffusion axis if
    new_dim is False. If new_dim is True, it will stack in a new dimension.
    If the diffusion axis is not input, it will be assumed that the diffusion is stored in 
    the dimension with the same size as the bval file.
    If more than one dimension match, it will be assumed that it is the last match.
    '''
    def __init__(self, label, entity_links, sidecar_entity, diffusion_axis = None, new_dim = False):
        """ """
        super().__init__(label, entity_links, sidecar_entity)
        self.diffusion_axis = diffusion_axis
        self.new_dim = new_dim

    def get_parameters(self):
        dict_parameters = super().get_parameters()
        # dict_parameters['diffusion_axis'] = np.uint8(self.diffusion_axis)
        return dict_parameters
    
    def _find_diffusion_axis(self, collection):
        '''Find the axis where the diffusion is stored'''
        proxy = nib.load(collection[0])
        # Load a bval file to get the number of directions
        bval = np.loadtxt(collection[0].replace('.nii.gz', '.bval'))
        n_dirs = bval.shape[0]

        # Identify the diffusion axis
        idxs = np.argwhere(np.array(proxy.shape) == n_dirs)[0]
        if len(idxs) > 1:
            self.diffusion_axis = idxs[-1]
        else:
            self.diffusion_axis = idxs[0]

    def _concatenate_bval_bvec(self, collection_nifti, output_name):
        collection_bval = [f.replace('.nii.gz', '.bval') for f in collection_nifti]
        collection_bvec = [f.replace('.nii.gz', '.bvec') for f in collection_nifti]

        # bval is a txt with one line, I just want to add at the end of the line
        bval = np.loadtxt(collection_bval[0])
        bval = bval.reshape((1, -1))
        for f in collection_bval[1:]:
            bval = np.concatenate((bval, np.loadtxt(f).reshape((1, -1))), axis = 1)
        np.savetxt(output_name + '.bval', bval, fmt = '%d')

        # bvec is a txt with 3 lines, I want to concatenate 3 lines at the end
        bvec = np.loadtxt(collection_bvec[0])
        for f in collection_bvec[1:]:
            bvec = np.concatenate((bvec, np.loadtxt(f)), axis = 1)
        np.savetxt(output_name + '.bvec', bvec, fmt = '%.6f')

    def apply(self, in_path, output_dir, in_path_sidecar=None, dwi_dataset = True):
        # If in_path is a file or a list of files, create a temporary directory and copy the files there
        if isinstance(in_path, str):
            if os.path.isfile(in_path):
                print('Warning: You are trying to stack a single file')
                in_path = [in_path]
                in_path = self._copy_files_to_temp_dir(in_path, output_dir = output_dir, dwi_dataset = dwi_dataset)
        elif isinstance(in_path, list):
                in_path = self._copy_files_to_temp_dir(in_path, in_path_sidecar, output_dir, dwi_dataset)

        collections = group_filenames_by_collection(in_path, self.label, self.entity_links, ext= '.nii.gz')
        output_files = []
        output_json = []
        for collection in collections:
            output_name = self._get_output_name(collection[0], output_dir)

            # Output nii.gz
            output_files.append(output_name + '.nii.gz')
            if self.new_dim:
                stack_nifti_files(collection, output_name + '.nii.gz')
            else:
                # Find the diffusion dimension
                if self.diffusion_axis is None:
                    self._find_diffusion_axis(collection)
                concatenate_nifti_files(collection, output_name + '.nii.gz', axis = self.diffusion_axis)
            
            # Output json
            collection_json = [f.replace('.nii.gz', '.json') for f in collection]
            output_json.append(output_name + '.json')
            self._write_json_sidecar(collection_json, output_name + '.json')
            
            # Output bval and bvec
            self._concatenate_bval_bvec(collection, output_name)

        return output_files, output_json


    
# "Unstack classes"

class Unstack(Stack):
    '''
    Unstack the files in a directory according to a given label and entity link.
    The output stack has the dimensionality - 1 of the input files.
    It also generates a json file with the metadata of the collection.
    The output files will be named according to the input files, but with the entity_split replaced by the index of the slice.
    The output json file will have the same name as the input json file, but with the entity_split replaced by the index of the slice.

    Parameters
    ----------
    entity_split : str
        The entity that will be split into multiple files. E.g. 'echo'
    sidecar_entity : str
        The name in the json sidecar of the parameter that is being linked.
        It will be used to generate the sidecar json file. E.g. 'EchoTime'
    axis : int
        The axis along which the files will be split. E.g. 0 for the first dimension, 1 for the second dimension, etc.
    zfill : int
        The number of digits to use for the entity_split naming. E.g. 2 for echo-01, echo-02, etc.
    '''

    def __init__(self, entity_split, sidecar_entity = "", axis = -1, zfill = 1):
        # This method only accept strings as entity_split and sidecar_entity
        if not isinstance(entity_split, str):
            raise ValueError('entity_split must be a string. Lists are not accepted')
        if not isinstance(sidecar_entity, str):
            raise ValueError('sidecar_entity must be a string. Lists are not accepted')
        
        self.entity_split   = entity_split
        self.sidecar_entity = sidecar_entity
        self.splitaxis      = axis
        self.zfill          = zfill

    def apply(self, in_path, output_dir, in_path_sidecar = None, dwi_dataset = False):
        '''
        Parameters
        ----------
        in_path :  str or list of str
            The directory containing the file(s) to be unstacked.
        output_dir : str
            Output directory
        in_path_sidecar : str or list of str, optional
            The directory containing the json sidecar file(s) to be unstacked.
        dwi_dataset : bool, optional
            For consistency with the other classes, but it is not used in this class (yet).
            The default is False.

        Returns
        -------
        output_files : list of str
            List of the output files
        output_json : list of str
            List of the output json files
        '''

        # If in_path is a folder, 
        if isinstance(in_path, str):
            if os.path.isdir(in_path):
                in_path = glob.glob(os.path.join(in_path, '*.nii.gz'))

        if dwi_dataset:
            print('Unstacking a DWI dataset was not tested - Use with caution.')

        output_files = []
        output_json = []
        for ip, isidecart in zip(in_path, in_path_sidecar):
            if not os.path.isfile(ip):
                raise ValueError(f'{ip} is not a file')
            
            proxy  = nib.load(ip)
            data   = proxy.get_fdata()
            n_vols = proxy.shape[self.splitaxis]

            for idx in range(n_vols):

                data_slice = np.take(data, idx, axis=self.splitaxis)
                dict_key, suffix_list = filename_to_dict(ip)
                dict_key[self.entity_split] = str(idx + 1).zfill(self.zfill)
                output_name = os.path.join(output_dir, dict_to_filename(dict_key, suffix_list) + '.nii.gz')

                if self.sidecar_entity:
                    # Get the json sidecar
                    if os.path.isfile(isidecart):
                        with open(isidecart, 'r') as f:
                            json_data = json.load(f)

                    split_value = json_data[self.sidecar_entity][idx]
                    json_data[self.sidecar_entity] = split_value

                    # Write the json sidecar
                    json_name = output_name.replace('.nii.gz', '.json')
                    with open(json_name, 'w') as f:
                        json.dump(json_data, f, indent=4)

                # Write the nifti file
                proxy_out = nib.Nifti1Image(data_slice, proxy.affine, proxy.header)
                nib.save(proxy_out, output_name)
                # If the json sidecar is not present, copy the input json sidecar
                if not self.sidecar_entity:
                    json_name = ip.replace('.nii.gz', '.json')
                    if os.path.isfile(json_name):
                        shutil.copy(ip.replace('.nii.gz', '.json'), output_name.replace('.nii.gz', '.json'))

                output_files.append(output_name)
                output_json.append(json_name)

        return output_files, output_json

class RemoveB0s(DWIStack):
    """ Delete the B0s from a subset of the datasets in the input directory.
    The subset is selected by a regular expression. The bval and bvec files are also modified.

    The axis in which the diffusion is stored in the nifti can be input. If nothing is input, it will be assumed that
    the diffusion is stored in the dimension with the same size as the bval file. 
    If more than one dimension match, it will be assumed that it is the last one. """

    def __init__(self, regexp = "*", diffusion_axis = None):
        '''
        Parameters
        ----------
        regexp : str
            Regular expression to select the datasets to remove the b0s among
            the ones passed in apply.
        diffusion_axis : int, optional
            Axis along which the diffusion is computed. The default is None.
            If None, it will be assumed that the diffusion is stored in the dimension with the same size as the bval file.
            If more than one dimension match, it will be assumed that it is the last match.
        
        Attributes
        ----------
        regexp : str
            Regular expression to select the datasets to remove the b0s.
        diffusion_axis : int
            Axis along which the diffusion is computed.
        '''
        
        if regexp is None:
            regexp = "*"

        self.regexp = regexp
        self.diffusion_axis = diffusion_axis
        super().__init__(label = 'dwi', entity_links = '', sidecar_entity = '')

    def _remove_bval_bvec_nifties(self, collection_nifti, output_name):
        '''Remove the b0s from the bval and bvec files and the nifti file
        
        Parameters
        ----------
        collection_nifti : list of str
            List of the nifti files to be modified.
        output_name : str
            Name of the output files without extension.
        '''
        collection_bval = [f.replace('.nii.gz', '.bval') for f in collection_nifti]
        collection_bvec = [f.replace('.nii.gz', '.bvec') for f in collection_nifti]

        # Read the bval and bvec files
        bval = np.loadtxt(collection_bval[0])
        bvec = np.loadtxt(collection_bvec[0])
        n_dirs = bval.shape[0]

        # Find the columns of bvec that correspond to the b0s
        idx_b0s = np.where(np.sum(bvec, axis = 0) == 0)[0]

        # Remove the b0s from bval and bvec
        bval = np.delete(bval, idx_b0s)
        bvec = np.delete(bvec, idx_b0s, axis = 1)

        # Save the bval and bvec files
        np.savetxt(output_name + '.bval', bval, fmt = '%d')
        np.savetxt(output_name + '.bvec', bvec, fmt = '%.6f')

        # Create a new nifti file without the b0s
        proxy = nib.load(collection_nifti[0])
        hdr = proxy.header
        data = np.asarray(proxy.dataobj)

        # Identify the diffusion axis
        if self.diffusion_axis is None:
            idxs = np.argwhere(np.array(data.shape) == n_dirs)[0]
            if len(idxs) > 1:
                self.diffusion_axis = idxs[-1]
            else:
                self.diffusion_axis = idxs[0]

        # Remove the b0s
        data = np.delete(data, idx_b0s, axis = self.diffusion_axis)
        hdr.set_data_dtype(data.dtype)
        nib.save(nib.Nifti1Image(data, None, hdr), output_name + '.nii.gz')
    
    def _remove_b0s(self, collection_nifti, output_name, idxs):
        """Remove the b0s from the nifti file"""
        proxy = nib.load(collection_nifti[0])
        hdr = proxy.header
        data = np.asarray(proxy.dataobj)
        data = np.delete(data, idxs, axis = self.diffusion_axis)
        hdr.set_data_dtype(data.dtype)
        nib.save(nib.Nifti1Image(data, None, hdr), output_name + '.nii.gz')

    def apply(self, in_path, output_dir, in_path_sidecar=None, dwi_dataset=True):

        if not dwi_dataset:
            raise ValueError('RemoveB0s can only be applied to DWI datasets')
        
        if isinstance(in_path, str):
            if os.path.isfile(in_path):
                in_path = [in_path]
                in_path = self._copy_files_to_temp_dir(in_path, None, output_dir = output_dir, dwi_dataset = dwi_dataset)
        elif isinstance(in_path, list):
                in_path = self._copy_files_to_temp_dir(in_path, in_path_sidecar, output_dir, dwi_dataset)

        # collections = group_filenames_by_collection(in_path, self.label, self.entity_links, ext= '.nii.gz')
        # In this case, the collections are the same as the input files
        collections = glob.glob(os.path.join(in_path, '*.nii.gz'))
        collections_sidecar = [f.replace('.nii.gz', '.json') for f in collections]

        in_remove_b0s = []
        for f in collections:
            # Check which files match the regexp
            if re.match(self.regexp, os.path.basename(f)):
                in_remove_b0s.append(f)

        if len(in_remove_b0s) == 0:
            warnings.warn('No files match the regular expression in the B0 removal step')
        
        for f in in_remove_b0s:
            self._remove_bval_bvec_nifties([f], f.replace('.nii.gz', ''))
        
        return collections, collections_sidecar