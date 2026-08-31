
import os
import nibabel as nib
import glob
import shutil
import json 
import numpy as np
from tabulate import tabulate

from .._base import Estimator

from ...utils import DEFAULT, filename_to_dict, get_file_name, matlab_array_to_numpy
from ...estimator.mwi.drivers import motor_recon_met2

class NonParametricMWF(Estimator):
    '''
    Object wrapper of https://github.com/ejcanalesr/multicomponent-T2-toolbox
    for MWI estimation. It also includes T2m0 (start T2 grid, default 10 ms),
    T2tf (intra-extra axonal water upper threshold, default 200 ms), T2csf
    (quasi-free water lower threshold, default 2000 ms) as tunable parameters.

    The software will save the estimated T2 distributions for
    each voxel (fsol_4D.nii.gz), the predicted signal (Est_Signal.nii.gz),
    as well as the following metrics derived from the spectrum:

    - MWF.nii.gz: Myelin Water Fraction
    - IEWF.nii.gz: Intra- and Extra-cellular Water Fraction
    - FWF.nii.gz: Free and quasi-free Water Fraction (i.e., T2 > 200ms) 
    - T2_M.nii.gz: Geometric mean T2 of the myelin water.
    - T2_IE.nii.gz: Geometric mean T2 of the intra- and extra-cellular water
    - TWC.nii.gz: Total Water Content, i.e., proton density
    - FA.nii.gz: Estimated Flip Angle per voxel
    - reg_param.nii.gz: Estimated regularization parameter per voxel
    
    If available, it uses GPU acceleration for EPG simulations.
    
    Parameters
    ----------
    minTE : float
        Minimum echo time (ms)
    nTE : int
        Number of echo times
    TR : float
        Repetition time (ms)
    fmask : str, optional
        Path to mask file. If not provided, the mask will be estimated
        from the data. The default is "".
    FA_method : str, optional
        Flip angle estimation method. Can be "spline", "brute-force" or "fixed".
        The default is "spline".
    FA_smooth : str, optional
        Smooth the estimated flip angle. Can be "yes" or "no". The default is "yes".
    denoise : str, optional
        Denoising method. Can be "TV", "NESMA" or "None". The default is "None".
    reg_method : str, optional
        Regularization method. Can be "NNLS", "T2SPARC", "X2", "L_curve", "GCV" or "BayesReg".
        The default is "X2".
    reg_matrix : str, optional
        Regularization matrix. Can be "I", "L1", "L2", "InvT2".
        The default is "I".
    numcores : int, optional
        Number of cores to use. The default is 1.
    myelin_T2_cutoff : float, optional
        T2 threshold for myelin water. The default is 20.
    T2m0 : float, optional
        Start T2 grid (ms). The default is 10.
    T2tf : float, optional
        Intra-extra axonal water upper threshold (ms). The default is 200.
    T2csf : float, optional
        Maximum T2 for the T2 grid (ms). The default is 2000.
    T1 : float, optional
        Fixed T1 value (ms) for all compartments. The default is 1500.
    Npc : int, optional
        Number of grid-points to use. The default is 32.
    '''

    software_name = "MulticomponentT2"
    accepts_mask = True 
    default_outputs = ['fsol_4D', 'Est_Signal', 'MWF', 'IEWF', 'FWF', 'T2_M', 'T2_IE', 'TWC', 'FA', 'reg_param']

    def __init__(self,
        minTE,
        nTE,
        TR,
        fmask = "",
        FA_method = "spline",
        FA_smooth = "yes",
        denoise = "None",
        reg_method = "X2",
        reg_matrix = "I",
        numcores = 1,
        myelin_T2_cutoff = 20,
        T2m0 = 10,
        T2tf = 200,
        T2csf = 2000,
        T1 = 1500,
        Npc = 32):

        self.check_args(locals())

        self.reg_method = reg_method
        self.reg_matrix = reg_matrix
        self.FA_method = FA_method
        self.FA_smooth = FA_smooth
        self.denoise = denoise
        self.TR = TR
        self.TE_min = minTE 
        self.nTE = nTE 
        self.myelin_T2_cutoff = myelin_T2_cutoff
        self.T2m0 = T2m0
        self.T2tf = T2tf
        self.T2csf = T2csf
        self.Npc = Npc
        self.T1 = T1

        self.numcores = numcores
        self.path_to_mask = fmask # path_to_mask for consistency with original toolbox

        # Set-up some extra stuff
        if reg_method == 'T2SPARC':
            self.reg_matrix = 'InvT2'

        TE_array = self.TE_min * np.arange(1,nTE+1)
        self.TE_array = np.array(TE_array)

    def check_args(self, kwargs):
        if kwargs['FA_method'] not in ["spline", "brute-force", "fixed"]:
            raise ValueError("FA_method is not in [spline, brute-force, fixed]")
        if kwargs['FA_smooth'] not in ['yes', 'no']:
            raise ValueError("FA_smooth has to be bool or 'yes' or 'no'")
        if kwargs['denoise'] not in ["TV", "NESMA", "None"]:
            raise ValueError("Denoise method unknown")
        if kwargs['reg_method'] not in ["NNLS", "T2SPARC", "X2", "L_curve", "GCV", "BayesReg"]:
            raise ValueError("Regularization method unknown")
        if kwargs['reg_matrix'] not in ["I", "L1", "L2", "InvT2"]:
            raise ValueError("Unknown regularization matrix")

    def print_options(self):
        headers =  [ 'Selected options             ',  '   '                   ]
        table   =  [
                   [ '1. Regularization method     ',  self.reg_method,             ],
                   [ '2. Regularization matrix     ',  self.reg_matrix,             ],
                   [ '3. FA estimation method      ',  self.FA_method,              ],
                   [ '4. Smooth image for FA est.  ',  self.FA_smooth,              ],
                   [ '5. Denoising method          ',  self.denoise,                ],
                   [ '6. TR(ms)                    ',  self.TR                      ],
                   [ '7. Min. TE                   ',  self.TE_min,                 ],
                   [ '8. Number of TEs             ',  self.nTE,                    ],
                   [ '9. Myelin T2-cutoff (ms)     ',  self.myelin_T2_cutoff,       ],
                   [ '10. T2m0 (ms)                ',  self.T2m0,                   ],
                   [ '11. T2tf (ms)                ',  self.T2tf,                   ],
                   [ '12. T2csf (ms)               ',  self.T2csf,                  ],
                   [ '13. Fixed T1 (ms)            ',  self.T1,                     ],
                   [ '14. Npc                      ',  self.Npc,                    ]
                   ]

        table_tabulated  = tabulate(table, headers=headers)
        print ('-------------------------------')
        print(table_tabulated)
        print()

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
        remove_params = ['TE_array', 'numcores', 'path_to_mask']
        [parameters.pop(p) for p in remove_params]

        # T2s = np.logspace(np.log10(T2m0), np.log10(T2csf), num=Npc, endpoint=True, base=10.0)
        # parameters['T2s'] = T2s.tolist()
        
        metadata = {
            'Sources' : paths,
            'EstimationSoftware': r'https://github.com/ejcanalesr/multicomponent-T2-toolbox',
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
            [fsol_4D, Est_Signal, MWF, IEWF, FWF, T2_M, T2_IE, TWC, FA, reg_param]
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
            tmp_dir = os.path.join("nobackup", f"sub-{sub}")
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
            motor_recon_met2(self.TE_array,
                            fname,
                            self.path_to_mask,
                            tmp_dir_run + '/',
                            self.TR,
                            self.reg_method,
                            self.reg_matrix,
                            self.denoise,
                            self.FA_method,
                            self.FA_smooth,
                            self.myelin_T2_cutoff,
                            self.numcores,
                            self.T2m0,
                            self.T2tf,
                            self.T2csf,
                            self.T1,
                            self.Npc,
                            use_gpu=True)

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

class MWF_REMMI(Estimator):
    '''
    Object wrapper for https://github.com/remmi-toolbox/remmi-matlab for using their 
    MWF estimation method.

    Parameters
    ----------
    echo_times : list of float
        List of echo times in ms
    regtyp : str
        Regularization type. Can be "..."
    regadj : float
        Regularization adjustment
    regweight : float
        Regularization weight
    minT2 : float
        Minimum T2 value
    maxT2 : float
        Maximum T2 value
    Npc : int
        Number of points in the fitted spectrum
    lb_mwf : float
        Lower bound for MWF
    ub_mwf : float
        Upper bound for MWF
    fixed_T1 : float
        Fixed T1 value
    path_to_mask : str, optional
        Path to the mask file. If not provided, no mask is used.
    '''

    software_name = "REMMI"
    accepts_mask = True
    default_outputs = ['B1', 'MWF', 'S', 'SNR']

    def __init__(self, echo_times, regtyp, regadj, regweight, minT2, maxT2, Npc, lb_mwf, ub_mwf, fixed_T1, min_theta = 160,
                 max_theta = 180, n_theta = 20, path_to_mask = ""):
        self.echo_times = echo_times
        self.regtyp = regtyp
        self.regadj = regadj
        self.regweight = regweight
        self.minT2 = minT2
        self.maxT2 = maxT2
        self.Npc = Npc
        self.lb_mwf = lb_mwf
        self.ub_mwf = ub_mwf
        self.min_theta = min_theta
        self.max_theta = max_theta
        self.n_theta = n_theta
        self.fixed_T1 = float(fixed_T1)
        self.path_to_mask = path_to_mask

    def compute_mwf(self, T_axis, S, lb, ub):
        m0 = np.sum(S, axis = -1)
        T_axis = np.array(T_axis)

        if self.path_to_mask == "":
            mask = m0 > 1e-8
        else:
            mask = nib.load(self.path_to_mask).get_fdata() > 0
            mask = np.squeeze(mask)

        mask_t2s = (T_axis >= lb) & (T_axis <= ub)
        mw = np.sum(S[..., mask_t2s], axis = -1)
        mwf = np.divide(mw, m0, out = np.zeros_like(mw), where = mask)
        return mwf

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
        remove_params = ['path_to_mask', 'echo_times']
        [parameters.pop(p) for p in remove_params]
        parameters_json = json.dumps(parameters, indent = 4)
        metadata = {
            'Sources' : paths,
            'EstimationSoftware': r'https://github.com/remmi-toolbox/remmi-matlab',
            'Parameters': parameters_json
            }
        
        outfile = output_name + '.json'
        with open(outfile, "w") as f:
            json.dump(metadata, f, indent = 4)

    def apply(self, in_path, output_dir, path_to_mask = ""):
        import matlab.engine

        eng = matlab.engine.start_matlab("-nodisplay -nosplash -nodesktop")
        eng.cd(DEFAULT.matlab_dir)

        if self.path_to_mask == "":
            self.path_to_mask = path_to_mask

        dims = nib.load(in_path).shape
        if len(dims) == 3:
            axis_labels = ['RO', 'PE1', 'NE']
        elif len(dims) == 4:
            axis_labels = ['RO', 'PE1', 'PE2', 'NE']
        elif len(dims) == 5:
            axis_labels = ['RO', 'PE1', 'PE2', 'NR', 'NE']
        else:
            raise ValueError("Input image must be 3D - 5D, where the last dimension is the echo time. "
                             "For the 3D and 4D cases the first dimensions are assumed to be spatial dims. "
                             "For the 5D case, the fourth dimension is assumed to be the repetition dimension.")
        
        in_path = os.path.abspath(in_path)
        path_to_mask = os.path.abspath(self.path_to_mask)
        out = eng.remmiMWF(in_path, path_to_mask, np.array(self.echo_times), axis_labels, self.regtyp,
                self.regadj, self.regweight, self.minT2, self.maxT2, self.Npc, self.lb_mwf, self.ub_mwf,
                self.fixed_T1, self.min_theta, self.max_theta, self.n_theta)
        eng.quit()

        out = matlab_array_to_numpy(out)
        self.spec_axis = list(np.round(np.squeeze(out['fitting']['T']), 6))

        # Output_dir
        try:
            output_dir = output_dir.format(software_name = self.software_name)
        except:
            output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        proxy = nib.load(in_path)
        # Check if any of the spatial dimensions is 1
        if 1 in proxy.shape:
            singleton_dims = [i for i, dim in enumerate(proxy.shape) if dim == 1]

        for key, value in out.items():
            if key in self.default_outputs:
                if key == 'MWF':
                    value = self.compute_mwf(self.spec_axis, out['S'], self.lb_mwf, self.ub_mwf)

                fname_out = self.get_output_name(in_path, [key], output_dir)
                if 1 in proxy.shape: # Add singleton dimensions
                    value = np.expand_dims(value, axis = singleton_dims)
                nib.save(nib.Nifti1Image(value, proxy.affine, proxy.header), fname_out + '.nii.gz')
                self.generate_json(in_path, fname_out)