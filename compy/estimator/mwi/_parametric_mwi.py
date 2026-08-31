import os
import glob
import shutil
import json 
import numpy as np

from ...utils import DEFAULT, filename_to_dict, get_file_name
from ...estimator.mwi.drivers import parametric_mwf
from .._base import Estimator

class ParametricMWF(Estimator):
    software_name = "CoMPy"
    accepts_mask = True 
    default_outputs = ['M0', 'Est_Signal', 'MWF', 'IEWF', 'FWF', 'T2_M', 'T2_IE', 'T2_FWF', 'FA', 'Residuals']

    def __init__(self, minTE, nTE, TR, steady_state = False,
                 x0 = [None, 0.1, 20, 0.89, 60, 0.01, 500],
                 bounds = [(0, None), (0, 1), (10, 40), (0, 1), (41, 200), (0, 1), (201, 500)],
                 method = 'trust-constr',
                 fixed_T2s = [False, False, False],
                 fixed_T1 = 1000, FA_method="spline", FA_smooth=True, fmask = "", use_gpu = True, numcores = 1):
        """
        Parametric MWF estimator with 3 compartments
        
        Parameters
        ----------
        minTE : float
            Minimum echo time in milliseconds.
        nTE : int
            Number of echo times.
        TR : float
            Repetition time in milliseconds.
        steady_state : bool
            If True, the model is fitted to the steady state signal.
        x0 : list of float
            Initial guess for the parameters of the model. The list must have 7
            values with the following order: [M0, MWF, T2_M, IEWF, T2_IE, FWF, T2_FWF].
        bounds : list of tuples
            Bounds for the parameters of the model. The list must have 7 tuples
            with the following order: [M0, MWF, T2_M, IEWF, T2_IE, FWF, T2_FWF].
        method : str
            Optimization method used to fit the model. Possible values are
            the ones from scipy.optimize.minimize and 'differential_evolution'.
        fixed_T2s : list of int or bool/None
            If an int, the T2s values of the short (myelin), medium (intra-extra) or
            long (free water) compartments are fixed.
        FA_method : str
            Method used to estimate the flip angle. Possible values are:
            'spline', 'brute-force', 'fixed'
        FA_smooth : bool
            If True, the data are smoothed before estimating the flip angle.
        fmask : str
            Path to the input mask. If not provided, the mask will be estimated
            from the data. The default is "".
        use_gpu : bool
            If True, the computation is done using the GPU if available. The default is True.
        numcores : int
            Number of cores used for the computation. The default is 1.
        """
        self.TR = TR
        self.TE_min = minTE
        self.nTE = nTE
        self.steady_state = steady_state
        self.FA_method = FA_method
        self.FA_smooth = FA_smooth
        self.path_to_mask = fmask
        self.numcores = numcores
        TE_array = self.TE_min * np.arange(1,nTE+1)
        self.TE_array = np.array(TE_array)
        self.fixed_T2s = fixed_T2s
        self.fixed_T1 = fixed_T1
        self.x0 = x0
        self.bounds = bounds
        self.method = method
        self.use_gpu = use_gpu

        
    def generate_json(self, sources, output_name):
        # https://bids-specification.readthedocs.io/en/stable/appendices/qmri.html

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
        remove_params = ['TE_array', 'use_gpu']
        [parameters.pop(p) for p in remove_params]
        metadata = {
            'Sources' : paths,
            'EstimationSoftware': r'https://github.com/CoM-BraiN',
            'Parameters': parameters
            }
        
        outfile = output_name + '.json'
        with open(outfile, "w") as f:
            json.dump(metadata, f, indent = 4)

    def apply(self, in_path, output_dir, tmp_dir = None, fmask = '', outputs = None):
        '''
        Parameters
        ----------
        in_path : list of str or str
            List of paths to the input files, path to
            the directory/single file to the input files.
            
        output_dir : str
            Final output dir. It will be created if it does not exist.
            If {software_name} is in the path, it will be replaced by the
            software name.

        tmp_dir : str
            Temporal dir where all the outputs of the software are stored.
            If None, a default directory is used.

        fmask : str
            Path to the input mask. If already in the constructor, this
            one is ignored.

        outputs : list of str
            Among the list of outputs, which ones are stored in output_dir
            with the proper BIDS name. Possible values are:
            ['M0', 'Est_Signal', 'MWF', 'IEWF', 'FWF', 'T2_M', 'T2_IE', 'T2_FWF', 'FA']
        '''
        
        # Input files
        if type(in_path) == list:
            fnames = in_path
        elif os.path.isdir(in_path):
            fnames = glob.glob(os.path.join(in_path,'*.nii.gz'))
        else:
            fnames = [in_path]
            
        print(f'{len(fnames)} files found')

        # Tmp dir
        if tmp_dir is None:
            dict_key, _= filename_to_dict(fnames[0])
            sub = dict_key['sub']
            tmp_dir = os.path.join(f"sub-{sub}")
        if not os.path.exists(tmp_dir):
            os.makedirs(tmp_dir)
            
        # Output_dir
        try:
            output_dir = output_dir.format(software_name = self.software_name)
        except:
            output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        # Mask
        if self.path_to_mask == '': # If mask not in the constructor, accept the passed one
            self.path_to_mask = fmask

        for idx, fname in enumerate(fnames):
            tmp_dir_run = os.path.join(tmp_dir, get_file_name(fname))
            if not os.path.exists(tmp_dir_run):
                os.makedirs(tmp_dir_run)

            print(f"Running volume {idx+1} out of {len(fnames)}")
            parametric_mwf(self.TE_array,
                fname,
                self.path_to_mask,
                tmp_dir_run + '/',
                self.TR,
                self.FA_method,
                self.FA_smooth,
                self.x0,               
                self.bounds,
                self.method,
                self.steady_state,
                self.fixed_T2s,
                self.fixed_T1,
                self.numcores,
                self.use_gpu,
                save_results=True)

            # Move the output to the derivates folder with the proper BIDS naming
            if outputs is None or len(outputs) == 0:
                outputs = self.default_outputs

            for o in outputs:
                if o not in self.default_outputs:
                    print(f'Output {o}.nii.gz does not exist')
                
                src = os.path.join(tmp_dir_run, f"{o}.nii.gz")
                dst = self.get_output_name(fname, [o], output_dir) + '.nii.gz'
                shutil.copyfile(src, dst)

            self.generate_json(fname, self.get_output_name(fname, ['MWI','maps'], output_dir)) # According to BIDS is one for output...

class MaximumLikelihoodMWF(Estimator):
    '''
    
    '''
    
    software_name = "MaximumLikelihoodMWF"
    accepts_mask = True 
    
    # TODO: Implement
    def __init__(self, TE_array, TR, path_to_mask = '', numcores = 1):
        pass
    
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

    def generate_json():
        pass