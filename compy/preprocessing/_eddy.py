import json
import os
import re

import numpy as np
import pandas as pd
import nibabel as nib
from nilearn.image import resample_to_img

from ..bids.io import load_json
from ._preprocessing import Preprocess

class TopUp(Preprocess):
    '''
    Topup correction with FSL command "topup". It assumes that the b0 images
    are in the same space (i.e., same size, same orientation, same voxel size)
    and the number of b0s is stored in the last dimension of the nifties.
    '''

    step_key = 'TU'
    accepts_mask = False
    
    def __init__(self, topup_dir,
                 regex_b0s_AP = r'.*dir-(PA|RL|SI)_.*desc-b0.*\.nii\.gz',
                 regex_b0s_PA = r'.*dir-(AP|LR|IS)_.*desc-b0.*\.nii\.gz',
                 config_file = 'b02b0.cnf',
                 fmetadata_AP = None, fmetadata_PA = None, 
                 PE_dir_AP = None, PE_dir_PA = None,
                 TE_AP = None, TE_PA = None,
                 manual_concat = False):
        '''
        Parameters
        ----------
        topup_dir : str
            Path to the directory where the acqparams.txt file will be saved.
            Default: None.
        regex_b0s_AP : str
            Regex to find the b0 images with AP phase encoding direction.
            Default: r'.*dir-(PA|RL|SI)_.*desc-b0.*\.nii\.gz'.
        regex_b0s_PA : str
            Regex to find the b0 images with PA phase encoding direction.
            Default: r'.*dir-(AP|LR|IS)_.*desc-b0.*\.nii\.gz'.
        config_file : str
            Path to the configuration file for topup. It could be also
            built-in options. Default: 'b02b0.cnf'.
            Options: 
                - b02b0_4.cnf: Recommended when the data matrix is an integer multiple of 4 in all direction
                - b02b0_2.cnf or b02b0.cnf: Recommended when the data matrix is an integer multiple of 2 in all direction
                - b02b0_1.cnf: Recommended when the data matrix is odd in one or more directions
        fmetadata_AP : str
            Path to the metadata file for the b0 images with AP phase encoding direction.
        fmetadata_PA : str
            Path to the metadata file for the b0 images with PA phase encoding direction.
        PE_dir_AP : str
            Phase encoding direction for the first b0 image (before unwarping).
            It overwrites the value from fmetadata_AP. Default: None.
        PE_dir_PA : str
            Phase encoding direction for the second b0 image (before unwarping).
            It overwrites the value from fmetadata_PA. Default: None.
        TE_AP : float
            Echo time for the first b0 image (before unwarping).
            It overwrites the value from fmetadata_AP. Default: None.
        TE_PA : float
            Echo time for the second b0 image (before unwarping).
            It overwrites the value from fmetadata_PA. Default: None.
        manual_concat : bool
            Flag to indicate if the data should be concatenated manually.
            Default: False.

        Attributes
        ----------
        PE_dir_AP : str
            Phase encoding direction for the first b0 image (before unwarping).
        PE_dir_PA : str
            Phase encoding direction for the second b0 image (before unwarping).
        PE_flag : bool
            Flag to indicate if the phase encoding direction is known before
            calling the "apply" method.
            If true, it ignores the fmetadata parameter in the "apply" method.
        TE_AP : float
            Echo time for the first b0 image (before unwarping).
        TE_PA : float
            Echo time for the second b0 image (before unwarping).
        TE_flag : bool
            Flag to indicate if the echo time is known before calling the "apply" method.
            If true, it ignores the fmetadata parameter in the "apply" method.
        unwarped_dir : str
            Path to the directory where the unwarped b0 images will be saved.
            If None, it does not save the unwarped b0 images.
        topup_dir : str
            Path to the directory where the acqparams.txt file will be saved.
        manual_concat : bool
            Flag to indicate if the data should be concatenated manually.
        config_file : str
            Path to the configuration file for topup.

        Notes
        --------
        If either fmetadata_AP or fmetadata_PA are known at the construction, the fmetadata
        in apply method is ignored, otherwise, it uses the fmetadata in apply.
        If the PE_dir_AP or PE_dir_PA are not known, it assumes PE_dir_AP = 'j' and
        PE_dir_PA = 'j-'.
        '''
        raise NotImplementedError

        if PE_dir_AP is not None and PE_dir_PA is not None:
            self.PE_dir_AP = PE_dir_AP
            self.PE_dir_PA = PE_dir_PA
            self.PE_flag = True
        elif fmetadata_AP is not None and fmetadata_PA is not None:
            self.PE_dir_AP = self.read_phase_encoding_direction(fmetadata_AP)
            self.PE_dir_PA = self.read_phase_encoding_direction(fmetadata_PA, invert = True)
            self.PE_flag = True
        elif PE_dir_AP is None and PE_dir_PA is None:
            self.PE_dir_AP = 'j'
            self.PE_dir_PA = 'j-'
            self.PE_flag = False
        else:
            raise ValueError('PE_dir_AP/fmetadata_dir_AP and PE_dir_PA/fmetadata_dir_PA must be both None or not None.')
        
        if TE_AP is not None and TE_PA is not None:
            self.TE_AP = TE_AP
            self.TE_PA = TE_PA
            self.TE_flag = True
        elif fmetadata_AP is not None and fmetadata_PA is not None:
            self.TE_AP = self.read_echo_time(fmetadata_AP)
            self.TE_PA = self.read_echo_time(fmetadata_PA)
            self.TE_flag = True
        elif TE_AP is None and TE_PA is None:
            self.TE_AP = 0
            self.TE_PA = 0
            self.TE_flag = False
        else:
            raise ValueError('TE_AP/fmetadata_dir_AP and TE_PA/fmetadata_dir_PA must be both None or not None.')
        

        self.regex_b0s_AP = regex_b0s_AP
        self.regex_b0s_PA = regex_b0s_PA
        self.topup_dir = topup_dir
        self.manual_concat = manual_concat
        self.config_file = config_file
        os.makedirs(self.topup_dir, exist_ok = True)

    def get_parameters(self):
        params = {'PE_dir_AP': self.PE_dir_AP, 'PE_dir_PA': self.PE_dir_PA,
                  'TE_AP': self.TE_AP, 'TE_PA': self.TE_PA}
        return params

    def read_phase_encoding_direction(self, fmetadata, invert = False):
        '''
        Read the phase encoding direction from the metadata file.
        Parameters
        ----------
        fmetadata : str
            Path to the metadata file.
        invert : bool
            Invert the phase encoding direction. Default: False.
            (Bruker does not invert the phase encoding direction metadata,
            you need to do it manually)
        '''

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

        if invert: # Add a - sign to the PE_dir
            PE_dir = PE_dir + '-'

        return PE_dir
        
    def read_echo_time(self, fmetadata):
        if fmetadata.endswith('.pkl'):
            df = pd.read_pickle(fmetadata)
        elif fmetadata.endswith('.csv'):
            df = pd.read_csv(fmetadata)
        elif fmetadata.endswith('.json'):
            with open(fmetadata) as json_data:
                metadata = json.load(json_data)
                df = pd.json_normalize(metadata)
                           
        fields = df.columns.values.tolist()
        if 'EchoTime' in fields:
            TE = df['EchoTime'][0] 
        else:
            TE = 0

        return TE
    
    def write_acqparams(self, nb0sAP, nb0sPA):
        '''
        Write the acqparams.txt file.
        Parameters
        ----------
        nb0sAP : int
            Number of b0 images with AP phase encoding direction.
        nb0sPA : int
            Number of b0 images with PA phase encoding direction.
        '''
        def append_line(lines, PE_dir, TE):
            if (PE_dir == 'i'):
                lines.append('1 0 0 '+str(TE))
            if (PE_dir == 'i-'):
                lines.append('-1 0 0 '+str(TE))
            if (PE_dir == 'j'):
                lines.append('0 1 0 '+str(TE))
            if (PE_dir == 'j-'):
                lines.append('0 -1 0 '+str(TE))
            if (PE_dir == 'k'):
                lines.append('0 0 1 '+str(TE))
            if (PE_dir == 'k-'):
                lines.append('0 0 -1 '+str(TE))
            
            return lines
        
        lines = []
        for k in range(nb0sAP):
            lines = append_line(lines, self.PE_dir_AP, self.TE_AP)

        for k in range(nb0sPA):
            lines = append_line(lines, self.PE_dir_PA, self.TE_PA)

        with open(os.path.join(self.topup_dir, 'acqparams.txt'), 'w') as f:
            for line in lines:
                f.write(line + '\n')

        return os.path.join(self.topup_dir, 'acqparams.txt')

    def concat_b0s(self, file_AP, file_PA):
        proxy_AP = nib.load(file_AP)
        proxy_PA = nib.load(file_PA)
        # Resample PA to the same size as AP
        proxy_PA = resample_to_img(proxy_PA, proxy_AP, interpolation='nearest')
        # Concatenate the files with AP and PA phase encoding directions into a single file
        APs_PAs = np.concatenate((proxy_AP.get_fdata(), proxy_PA.get_fdata()), axis=-1)
        return APs_PAs

    def concat_b0s_single_slice(self, file_AP, file_PA):
        """ Concatenate the files with AP and PA phase encoding directions into a single file 
        for single slice acquisitions. nipy resample does not work properly in this case, at least 
        in the Bruker scanner. """

        proxy_AP = nib.load(file_AP)
        proxy_PA = nib.load(file_PA)

        proxy_PA_data = proxy_PA.get_fdata()
        # Reorder the PA data to match the AP data
        proxy_PA_data = proxy_PA_data[::-1, ::-1, ...]

        APs_PAs = np.concatenate((proxy_AP.get_fdata(), proxy_PA_data), axis=-1)
        return APs_PAs

    def apply(self, in_path, in_path_sidecar):
        """
        Parameters
        ----------
        in_path : list of str
            Path to the directory where the b0 images are stored.
             
            If no regex is input on construction, It requires that
            the filenames contain the phase encoding direction (e.g., AP
            or PA) and a desc-b0 string (e.g., dir-AP_run-01_desc-b0.nii.gz).
        """
        
        if not isinstance(in_path, list):
            raise ValueError('Input must be a list.')
        
        if len(in_path) < 2:
            raise ValueError('Input must be a list with at least two files.')
        
        # Prepare paths
        warped_b0s_file   = os.path.join(self.topup_dir, 'APs_PAs.nii.gz')
        topup_file        = os.path.join(self.topup_dir, 'topup_results_')
        unwarped_b0s_file = os.path.join(self.topup_dir, 'unwarped_b0s.nii.gz')

        # Check which files in th list match the regex "dir-{PA|RL|SI}_*desc-b0*.nii.gz"
        files_AP = [(file, sidecar) for (file, sidecar) in zip(in_path, in_path_sidecar) if re.match(self.regex_b0s_PA, file)]
        files_PA = [(file, sidecar) for (file, sidecar) in zip(in_path, in_path_sidecar) if re.match(self.regex_b0s_AP, file)]

        if len(files_AP) == 0 or len(files_PA) == 0:
            raise ValueError('Could not find files with AP and PA phase encoding directions. Check the regex_b0s parameter.')
        elif len(files_AP) > 1 or len(files_PA) > 1:
            raise ValueError('Found more than one file with AP or PA phase encoding direction. Check the regex_b0s parameter.')

        sidecar_AP = files_AP[0][1]
        files_AP = files_AP[0][0]
        sidecar_PA = files_PA[0][1]
        files_PA = files_PA[0][0]

        if not self.PE_flag:
            self.PE_dir_AP = self.read_phase_encoding_direction(sidecar_AP)
            self.PE_dir_PA = self.read_phase_encoding_direction(sidecar_PA, invert = True)
        if not self.TE_flag:
            self.TE_AP = self.read_echo_time(sidecar_AP)
            self.TE_PA = self.read_echo_time(sidecar_PA)

        # Get the number of b0s with AP and PA phase encoding directions
        # Load the nifti files to get the number of volumes
        proxy_AP = nib.load(files_AP)
        proxy_PA = nib.load(files_PA)
        nb0sAP = proxy_AP.shape[-1]
        nb0sPA = proxy_PA.shape[-1]

        # Write the acqparams.txt file
        acqparams_path = self.write_acqparams(nb0sAP, nb0sPA)
        
        # Concatenate the files with AP and PA phase encoding directions
        # into a single file
        if not self.manual_concat:
            APs_PAs = self.concat_b0s(files_AP, files_PA)
        else:
            APs_PAs = self.concat_b0s_single_slice(files_AP, files_PA)
        
        # If 3D, add a 4th dimension in the one to last position
        if len(APs_PAs.shape) == 3:
            APs_PAs = np.expand_dims(APs_PAs, axis = -2)

        nib.save(nib.Nifti1Image(APs_PAs, proxy_AP.affine, proxy_AP.header), warped_b0s_file)

        # Run topup
        if os.name == 'nt':
            raise NotImplementedError
        else:
            os.system(f"topup -v --imain={warped_b0s_file} --datain={acqparams_path} --config={self.config_file} --out={topup_file} --iout={unwarped_b0s_file}")
        
        return topup_file

class Eddy(Preprocess):
    '''
    Eddy current correction with FSL command "eddy".
    '''

    step_key = "E"
    accepts_mask = True
    
    def __init__(self, topup_dir, fmask) -> None:
        super().__init__()
        self.topup = topup_dir
        self.fmask = fmask
        raise NotImplementedError
    
    def get_parameters(self):
        params = {'topup_dir': self.topup, 'fmask': self.fmask}
        return params
    
    def write_slspec(self, fmetadata, topup_folder):
        # Load the metadata file
        metadata = load_json(fmetadata)
        
        MB = None
        PF = None
        ST = None
        if 'MultibandAccelerationFactor' in metadata.keys():
            MB = metadata['MultibandAccelerationFactor']
        if 'PartialFourier' in metadata.keys():
            PF = metadata['PartialFourier']
        if 'SliceTiming' in metadata.keys():
            ST = metadata['SliceTiming']
            ST = np.array(metadata['SliceTiming']) 
            sindx = np.argsort(ST)
            sortedslicetimes = ST[sindx]
            mb = len(sortedslicetimes)/(np.sum((np.diff(sortedslicetimes)!=0).astype(float))+1)
            slspec = np.reshape(sindx, (int(mb),int(len(sindx)/mb)), order="F")
            np.savetxt(os.path.join(topup_folder,'slspec.txt'), slspec.T, fmt='%3d', delimiter=' ')        
        return os.path.join(topup_folder,'slspec.txt')
    
    def write_index(self, n_dirs):
        # Write the index.txt file with as many ones as the number of directions
        # in a single line
        with open(os.path.join(self.topup,'index.txt'), 'w') as f:
            for k in range(n_dirs):
                f.write('1 ')
            f.write('\n')
        
        return os.path.join(self.topup,'index.txt')

    def correct_bvals_bvecs(self, bval_file, bvec_file):
        bvals = np.loadtxt(bval_file)
        bvecs = np.loadtxt(bvec_file)

        #BVALUES
        tosave = bvals
        np.savetxt(os.path.join(self.topup,'eddy_bvals.txt'),tosave,fmt='%.10f') # Check if correct col/row
        #BVALUES
        tosave = np.c_[bvecs[0,:],bvecs[1,:],bvecs[2,:]]
        np.savetxt(os.path.join(self.topup,'eddy_bvecs.txt'),tosave,fmt='%.10f')

        return os.path.join(self.topup,'eddy_bvals.txt'), os.path.join(self.topup,'eddy_bvecs.txt')
    
    def apply(self, in_path, output_dir, fmetadata, fmask = None):
        '''
        Run the method

        Parameters
        ----------
        in_path : str
            Input file
        output_dir : str
            Output directory
        fmask : str
            Path to the mask file. Default: None.
            
        Returns
        -------
        output_file : str
            File path to the output file
        '''
        if os.path.isdir(in_path):
            raise IsADirectoryError

        if fmask is None and self.fmask is None:
            raise ValueError('fmask must be provided.')
        elif self.fmask is not None:
            fmask = self.fmask

        n_dirs = nib.load(in_path).shape[-1]


        slspec_in  = self.write_slspec(fmetadata, self.topup)
        index_in   = self.write_index(n_dirs)

        bvec_file  = fmetadata.replace('.json', '.bvec')
        bval_file  = fmetadata.replace('.json', '.bval')

        bval_file, bvec_file = self.correct_bvals_bvecs(bval_file, bvec_file)

        acqp_file = os.path.join(self.topup, 'acqparams.txt')
        topup_file = os.path.join(self.topup, 'topup_results_')
        output_file = self.get_output_name(in_path, output_dir)

        if os.name == 'nt':
            raise NotImplementedError
        else:
            full_command = f"eddy_cuda10.2 --imain={in_path} --mask={fmask} --acqp={acqp_file} --index={index_in} --bvecs={bvec_file} --bvals={bval_file} --topup={topup_file} --out={output_file}"
            full_command = full_command + f" --niter=8 --fwhm=10,6,4,2,0,0,0,0 --repol --ol_type=both --mporder=8 --s2v_niter=8 --data_is_shelled --slspec={slspec_in} --verbose"
            os.system(full_command)

        return output_file