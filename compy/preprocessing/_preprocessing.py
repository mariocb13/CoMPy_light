import glob
import os
import re
import shutil
from abc  import ABC, abstractmethod
from copy import deepcopy

import numpy as np

from ..utils   import dict_to_filename, filename_to_dict, get_file_name, rm_extension
from ..bids.io import generate_derivates_json, load_json
from ._stack   import Stack


class Pipeline(object):
    '''
    Pipeline with preprocessing steps.

    Parameters
    ----------
    steps : list of tuple
        List of (name, transform) tuples (implementing `apply`) that
        are chained in sequential order.
        
    ignore_step_key : bool
        If True, the step_key will not be added to the output file name
        (Each step has a step_key attribute that is added to the output file name
        to easily identify the preprocessing steps applied)

    Attributes
    ----------
    steps : list of tuple
        List of (name, transform) tuples (implementing `apply`) that
        are chained in sequential order.

    Example
    --------
    workflow = Pipeline([
        ('Mask', MaskDipy(vol_idx=range(20))),
        ('MPPCA', MPPCA()),
        ('Degibbs', Degibbs())
    ])
    
    Notes
    -----
    Stack step is only added at the beginning of the pipeline.
    '''

    def __init__(self, steps = [], ignore_step_key = False):
        self.steps = steps
        self.ignore_step_key = ignore_step_key

    def remove_step(self, idx):
        '''
        Remove a step from the pipeline

        Parameters
        ----------
        idx : int
            Index of the step to remove
        '''
        del self.steps[idx]
    
    def remove_step_by_name(self, name):
        '''
        Remove a step from the pipeline

        Parameters
        ----------
        name : str
            Name of the step to remove
        '''
        for idx, (step_name, _) in enumerate(self.steps):
            if step_name == name:
                del self.steps[idx]
                break

    def add_step(self, idx, step):
        '''
        Add a step to the pipeline

        Parameters
        ----------
        idx : int
            Index where the step will be inserted. If negative, it will be
            inserted at the position len(steps) + idx + 1
        step : tuple
            Tuple with the step name and the step object
        '''
        if idx < 0:
            idx = len(self.steps) + idx + 1

        self.steps.insert(idx, step)
            
    def _get_output_name(self, fname, output_dir, output_desc = None):
        fname = get_file_name(fname, rm_ext = True)
        dict_key, suffix_list = filename_to_dict(fname)

        if output_desc == None:
            if 'desc' in dict_key.keys():
                dict_key['desc'] = dict_key['desc']
        elif output_desc == '':
            if 'desc' in dict_key.keys():
                del dict_key['desc']
        else:
            dict_key['desc'] = output_desc
        output_name = dict_to_filename(dict_key, suffix_list)

        return os.path.join(output_dir, output_name + '.nii.gz')

    def _apply_file(self, in_path, output_dir):
        '''
        Apply all the preprocessing steps. 

        Parameters
        ----------
        in_path :  list of str
            List with NIFTI files path. 
            Assumes that the json sidecars are in the same folder with the same name.
        output_dir : 
            Output directory (Temporary folder)

        Returns
        ---------
        processing_path : list of str
            Paths to the final result of the processing
        processing_path_sidecar : list of str
            Paths to the json sidecars. They can be different from processing_path
            because Stack steps modifies the json sidecars, but not the rests of steps.
        '''

        # Move files to a temporary folder in output_dir
        output_dir_step = os.path.join(output_dir, 'init')
        os.makedirs(output_dir_step, exist_ok=True) # create_folder_with_timestamp(output_dir)
        processing_path = []
        preprocessing_path_sidecar = []
        dwi_dataset_flag = False

        for fname in in_path:
            processing_path.append(shutil.copy(fname, output_dir_step))
            # If the sidecar exists, copy it as well
            if os.path.isfile(fname.replace('.nii.gz', '.json')):
                preprocessing_path_sidecar.append(shutil.copy(fname.replace('.nii.gz', '.json'), output_dir_step))
            # If bval and bvec files exist, copy them as well
            if os.path.isfile(fname.replace('.nii.gz', '.bval')):
                shutil.copy(fname.replace('.nii.gz', '.bval'), output_dir_step)
                shutil.copy(fname.replace('.nii.gz', '.bvec'), output_dir_step)
                dwi_dataset_flag = True

        for idx, (step_name, preprocess) in enumerate(self.steps): 
            print(f' Step {idx + 1}: {step_name}')
            output_dir_step = os.path.join(output_dir, step_name.replace(' ', '_'))
            os.makedirs(output_dir_step, exist_ok=True)

            if isinstance(preprocess, Stack): # Stack cannot be applied to single files
                processing_path, preprocessing_path_sidecar = preprocess.apply(
                    in_path = processing_path,
                    output_dir = output_dir_step,
                    in_path_sidecar=preprocessing_path_sidecar,     # Stack steps modifies the json sidecars
                    dwi_dataset=dwi_dataset_flag)                   # Stack steps modifies the bval and bvec files
                
            elif preprocess.step_key == 'TU':  # TopUp cannot be applied to single files
                preprocess.apply(in_path = processing_path, in_path_sidecar=preprocessing_path_sidecar)

            else: # Single file loop
                step_key = deepcopy(preprocess.step_key)
                if self.ignore_step_key and preprocess.step_key:
                    preprocess.ignore_step_key()

                fname_mask = []
                processed_path = []
                for j, fname in enumerate(processing_path): # tqdm?
                    if isinstance(preprocess, Mask):
                        if fname_mask and j > 0: # If this is the second Mask step, remove the previous mask
                            fname_mask = []
                        fname_mask.append(preprocess.apply(in_path = fname, output_dir = output_dir_step))
                        processed_path = processing_path
                    else:
                        if isinstance(preprocess, Checkpoint):
                            preprocess.apply(in_path = fname, in_path_sidecar=preprocessing_path_sidecar[j], dwi_dataset=dwi_dataset_flag)
                            processed_path.append(fname)
                        elif step_key == 'G': # Degibbs case
                            fname_out = preprocess.apply(in_path = fname, output_dir = output_dir_step, fmetadata = preprocessing_path_sidecar[j])
                            processed_path.append(fname_out)
                        elif step_key == 'E': # Eddy case
                            if fname_mask:
                                fname_out = preprocess.apply(in_path = fname, output_dir = output_dir_step,
                                                              fmetadata = preprocessing_path_sidecar[j],
                                                              fmask = fname_mask[j])
                            else:
                                fname_out = preprocess.apply(in_path = fname, 
                                                             output_dir = output_dir_step,
                                                             fmetadata = preprocessing_path_sidecar[j])
                            processed_path.append(fname_out)
                        elif step_key == 'MRtrix_B': # Bias field of MRtrix - Needs bval and bvec files
                            fbval = preprocessing_path_sidecar[j].replace('.json', '.bval')
                            fbvec = preprocessing_path_sidecar[j].replace('.json', '.bvec')
                            if fname_mask:
                                fname_out = preprocess.apply(in_path = fname,
                                                             output_dir = output_dir_step,
                                                             fbval = fbval,
                                                             fbvec = fbvec,
                                                             fmask = fname_mask[j])
                            else:
                                fname_out = preprocess.apply(in_path = fname,
                                                             output_dir = output_dir_step,
                                                             fbval = fbval,
                                                             fbvec = fbvec)
                            processed_path.append(fname_out)
                        else:
                            if preprocess.accepts_mask and fname_mask:
                                fname_out = preprocess.apply(in_path = fname, output_dir = output_dir_step, fmask = fname_mask[j])
                            else:
                                fname_out = preprocess.apply(in_path = fname, output_dir = output_dir_step)
                            processed_path.append(fname_out)
                
                if self.ignore_step_key:
                    preprocess.step_key = step_key
                    
                processing_path = deepcopy(processed_path)

        return processing_path, preprocessing_path_sidecar

    def _write_json_sidecar(self, input_file, output_name):
        
        input_file = rm_extension(input_file)
        output_name = rm_extension(output_name) + '.json'
        input_sidecar = load_json(input_file + '.json')
        
        if 'Sources' in input_sidecar.keys():
            sources = input_sidecar['Sources']
        else:
            sources = [input_file + '.nii.gz']
        
        # Remove Sources from the (constant) parameters
        dict_constant = input_sidecar.copy()
        try:
            del dict_constant['Sources']
        except:
            pass
        
        pipeline = {}
        for step in self.steps:
            if not (isinstance(step[1], Checkpoint) or isinstance(step[1], Mask)):
                params = step[1].get_parameters()
                params_copy = deepcopy(params)
                for param in params:
                    if isinstance(params[param], np.ndarray):
                        params_copy[param] = params[param].tolist()
                    elif isinstance(params[param], np.int64):
                        params_copy[param] = int(params[param])
                pipeline[step[0]] = params_copy
                
        dict_var = None        
        if pipeline != {}: 
            dict_var = {'Pipeline': pipeline}        
        
        generate_derivates_json(sources, parameters_constant = dict_constant, parameters_vary=dict_var, output_name = output_name)
        
    def apply(self, in_path, tmp_dir, output_dir, input_regex = None, output_desc = None):
        '''
        Apply all the transformers one after the other and transform the
        data. Input can be either a directory with NIFTI files or a single
        NIFTI file.
        
        If self.steps is an empty list, it returns the input files

        Parameters
        ----------
        in_path :  str
            Path to the raw file/folder with files
        tmp_dir : str
            Path to a temporal directory for intermediate preprocessing steps.
        output_dir : str
            Output directory
        input_regex : str
            Pattern that should match the input files. Only necessary if
            in_path is a directory. In general, it will be "*<label>".
        output_desc : None or str
            The output of preprocessed/cleaned data is indicated with the
            BIDS-entity "desc". If None, it is indicated using the applied
            "step-key" of every method. Otherwise, it uses the input.

        Returns
        ---------
        output_names : list of str
            Path to the final result of the processing
        '''

        # If no preprocessing is applied, return the input files result_nifti, result_sidecar
        if not self.steps:
            print('No preprocessing applied!')
            if os.path.isdir(in_path):
                result_nifti = glob.glob(os.path.join(in_path, '*.nii.gz'))
                result_nifti = [f for f in result_nifti if re.match(input_regex, os.path.basename(f))]
            else:
                result_nifti = in_path

            output_names = []
            for src in result_nifti:
                dst = self._get_output_name(src, output_dir, output_desc)
                shutil.copyfile(src, dst)
                shutil.copyfile(src.replace('.nii.gz', '.json'), dst.replace('.nii.gz', '.json')) 
                output_names.append(dst)

                # Check if a bval and bvec files exist
                if os.path.isfile(src.replace('.nii.gz', '.bval')):
                    _ = shutil.copyfile(src.replace('.nii.gz', '.bval'), dst.replace('.nii.gz', '.bval'))
                    _ = shutil.copyfile(src.replace('.nii.gz', '.bvec'), dst.replace('.nii.gz', '.bvec'))

            return output_names

        # If the first steps is an instance of Stack, rewrite "in_path" to the output of the step
        # while len(self.steps) > 0 and isinstance(self.steps[0][1], Stack):
        #     print(f'Step 0: {self.steps[0][0]}')
        #     aux_dir = create_folder_with_timestamp(tmp_dir)
        #     R = self.steps[0][1]
        #     R.apply(in_path = in_path, output_dir = aux_dir)
        #     in_path = aux_dir
        #     del self.steps[0]

        # If tmp dir exists, remove it
        if os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir)
        os.makedirs(tmp_dir, exist_ok=True)
        
        # Start preprocessing
        if os.path.isdir(in_path): # Directory with NIFTI files
            files = glob.glob(os.path.join(in_path, '*.nii.gz'))
            # Filter files using the regex
            filtered_files = [f for f in files if re.match(input_regex, os.path.basename(f))]
            in_path = filtered_files

            print(f'{len(in_path)} files found')
            result_nifti, result_sidecar = self._apply_file(in_path, tmp_dir)

        elif os.path.isfile(in_path): # Single NIFTI file
            in_path = [in_path]
            result_nifti, result_sidecar = self._apply_file(in_path, tmp_dir)
            
        elif isinstance(in_path, list): # List of NIFTI files
            result_nifti, result_sidecar = self._apply_file(in_path, tmp_dir)

        else:
            print('Warning: Input path not recognized (it should be a folder, a file or a list of files)')
            print(f'The input path used was "{in_path}"')
            return []

        output_names = []
        for src, sidecar in zip(result_nifti, result_sidecar):
            dst = self._get_output_name(src, output_dir, output_desc)
            self._write_json_sidecar(sidecar, dst) # Updates the sidecar with the processing steps applied
            shutil.copyfile(src, dst) 
            output_names.append(dst)

            # Check if a bval and bvec files exist
            if os.path.isfile(sidecar.replace('.json', '.bval')):
                _ = shutil.copyfile(sidecar.replace('.json', '.bval'), dst.replace('.nii.gz', '.bval'))
                _ = shutil.copyfile(sidecar.replace('.json', '.bvec'), dst.replace('.nii.gz', '.bvec'))

        return output_names

class Preprocess(ABC):
    '''
    Abstract class for preprocessing methods
    '''

    @property
    @abstractmethod
    def step_key(self):
        pass

    @property
    @abstractmethod
    def accepts_mask(self):
        pass

    # def __getattribute__(self, __name: str) -> Any:
    #     return super().__getattribute__(__name)

    @abstractmethod
    def apply(self, in_path, output_dir):
        '''
        Parameters
        ----------
        in_path :  str
            Path to the input file. Currently the methods does not support inputting folders. 
        output_dir : str
            Output directory
        '''
        pass

    def ignore_step_key(self):
        '''
        If True, the step_key will not be added to the output file name
        '''
        self.step_key = ''
    
    def get_output_name(self, fname, output_dir):
        fname = get_file_name(fname, rm_ext = True)
        dict_key, suffix_list = filename_to_dict(fname)

        if self.step_key != '':
            if "desc" in list(dict_key.keys()):
                dict_key["desc"] = dict_key["desc"] + self.step_key
            else:
                dict_key["desc"] = self.step_key

        # if len(suffix_list) < 2: # Non-BIDS approach... BIDS uses a dict_key "desc"
        #     suffix_list.append(self.step_key)
        # else:
        #     suffix_list[-1] = suffix_list[-1] + self.step_key

        output_name = dict_to_filename(dict_key, suffix_list)
        return os.path.join(output_dir, output_name + '.nii.gz')

class Mask(ABC):
    '''
    Abstract class for masking methods
    '''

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
    
    def get_output_name(self, fname, output_dir, label = None, desc = None):
        fname = get_file_name(fname, rm_ext = True)
        dict_key, suffix_list = filename_to_dict(fname)

        suffix_list = ["mask"]

        dict_key_out = {}

        # I am only saving sub and ses, although according to BIDS, I should save all the entities
        dict_key_out["sub"] = dict_key["sub"]
        if "ses" in dict_key.keys():
            dict_key_out["ses"] = dict_key["ses"]
        
        # For masks, bids also uses ["space", "res", "den", "label", "desc"]
        # https://bids-specification.readthedocs.io/en/v1.7.0/05-derivatives/03-imaging.html
        if label:
            dict_key_out["label"] = label
        if desc:
            dict_key_out["desc"] = desc

        output_name = dict_to_filename(dict_key_out, suffix_list)
        return os.path.join(output_dir, output_name + '.nii.gz')
    
class Checkpoint(object):
    '''
    Class for saving the intermediate results of the preprocessing steps
    
    Parameters
    ----------
    checkpoint_dir : str
        Directory where the intermediate results will be saved
    save_json : bool
        If True, it will save the json files as well
        
    Attributes
    ----------
    checkpoint_dir : str
        Directory where the intermediate results will be saved
    save_json : bool
        If True, it will save the json files as well. Default: False
    '''
    step_key = ""
    
    def __init__(self, checkpoint_dir, save_json = False):
        self.checkpoint_dir = checkpoint_dir
        self.save_json = save_json
    
    def _save_json(self, fname):
        fname_json = rm_extension(fname) + '.json'
        try:
            shutil.copyfile(fname_json, os.path.join(self.checkpoint_dir, os.path.basename(fname_json)))
        except FileNotFoundError:
            print(f'JSON file {fname_json} not found')
        
    def _save_bvecs(self, fname):
        fname = rm_extension(fname)
        fname_bval = fname + '.bval'
        fname_bvec = fname + '.bvec'
        try:
            shutil.copyfile(fname_bval, os.path.join(self.checkpoint_dir, os.path.basename(fname_bval)))
            shutil.copyfile(fname_bvec, os.path.join(self.checkpoint_dir, os.path.basename(fname_bvec)))
        except FileNotFoundError:
            print(f'bval/bvec file {fname_bval} not found')

    def apply(self, in_path, in_path_sidecar, dwi_dataset):
        '''
        Parameters
        ----------
        in_path :  str path
            Single NIFTI file/folder path.
            If it is a folder, it will copy all the files.
        '''
        
        # # List of files
        # if isinstance(in_path, list):
        #     for fname in in_path:
        #         shutil.copyfile(fname, os.path.join(self.checkpoint_dir, os.path.basename(fname)))
        #         if self.save_json:
        #             self._save_json(fname)
                    
        # # Directory
        # elif os.path.isdir(in_path):
        #     files = glob.glob(os.path.join(in_path, '*'))
        #     for fname in files:
        #         shutil.copyfile(fname, os.path.join(self.checkpoint_dir, os.path.basename(fname)))
        #         if self.save_json:
        #             self._save_json(fname)
                            
        # Single file
        if os.path.isfile(in_path):
            shutil.copyfile(in_path, os.path.join(self.checkpoint_dir, os.path.basename(in_path)))
            if self.save_json:
                self._save_json(in_path_sidecar)
            if dwi_dataset:
                self._save_bvecs(in_path_sidecar)

        else:
            print("Only files is supported for Checkpoint")