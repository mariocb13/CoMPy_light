import json
import os
import re
import numpy as np
import nibabel as nib

from ...utils import DEFAULT, filename_to_dict, matlab_array_to_numpy
from ...estimator.ir.drivers import fit_qmt
from .._base import Estimator

class irFSE(Estimator):
    
    software_name = "CoMPy"
    accepts_mask = True

    def __init__(self, inversion_times, delay_times, path_to_mask = ""):
        self.inversion_times = inversion_times
        self.delay_times = delay_times
        self.path_to_mask = path_to_mask
        raise NotImplementedError("This method is not yet implemented - please use REMMI_qMT instead.")

    def generate_json(self, sources, output_name):
        if type(sources) != list:
            sources = [sources]
        sources.append(self.path_to_mask)
        
        paths = []
        data_dir = DEFAULT.base_dir
        for source in sources:
            if data_dir in source:
                source.replace(data_dir, '')
            paths.append(source)

        # parameters = self.__dict__.copy()
        # remove_params = ['TE_array']
        # [parameters.pop(p) for p in remove_params]
        metadata = {
            'Sources' : paths,
            'EstimationSoftware': r'https://github.com/CoM-BraiN/CoMPy',
            # 'Parameters': parameters
            }
        
        outfile = output_name + '.json'
        with open(outfile, "w") as f:
            json.dump(metadata, f, indent = 4)

    def apply(self, in_path, output_dir, fmask = "", tmp_dir = None):
        
        # Input files
        if type(in_path) == list:
            fnames = in_path
        elif os.path.isdir(in_path): # Check the files ending in nii.gz or nii
            fnames = os.listdir(in_path)
            fnames = [os.path.join(in_path, f) for f in fnames if re.search(r'\.nii(\.gz)?$', f)]
        else:
            fnames = [in_path]

        print(f'{len(fnames)} files found')

        # Tmp dir
        if tmp_dir is None:
            dict_key, _= filename_to_dict(fnames[0])
            sub = dict_key['sub']
            tmp_dir = os.path.join(DEFAULT.preprocessing_dir, f"sub-{sub}")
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
            qMTout = fit_qmt(fname, self.inversion_times, self.delay_times, self.path_to_mask)

            # Save nifti
            proxy = nib.load(fname)
            for key, value in qMTout.items():
                # if key == 'fitting':
                #     continue
                fname_out = self.get_output_name(fname, [key], output_dir) 
                nib.save(nib.Nifti1Image(value, proxy.affine, proxy.header), fname_out + '.nii.gz')

                # Save json
                fname_out = self.get_output_name(fname, [key], output_dir) 
                self.generate_json(fname, fname_out + '.json')

            print(f"Done with volume {idx+1} out of {len(fnames)}")

class irFSE_REMMI(Estimator):
    '''
    Object wrapper for https://github.com/remmi-toolbox/remmi-matlab for using their 
    qMT estimation method.

    Parameters
    '''

    software_name = "REMMI"
    accepts_mask = True

    def __init__(self, inversion_times, delay_time, path_to_mask = ""):
        self.inversion_times = inversion_times
        self.delay_time = delay_time
        self.path_to_mask = path_to_mask

    def generate_json(self, sources, output_name):
        if type(sources) != list:
            sources = [sources]
        sources.append(self.path_to_mask)
        
        paths = []
        data_dir = DEFAULT.base_dir
        for source in sources:
            if data_dir in source:
                source.replace(data_dir, '')
            paths.append(source)

        metadata = {
            'Sources' : paths,
            'EstimationSoftware': r'https://github.com/remmi-toolbox/remmi-matlab',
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
        if self.path_to_mask == "":
            raise ValueError("Mask is required for REMMI_qMT")

        dims = nib.load(in_path).shape
        if len(dims) == 3:
            axis_labels = ['RO', 'PE1', 'IR']
        elif len(dims) == 4:
            axis_labels = ['RO', 'PE1', 'PE2', 'IR']
        else:
            raise ValueError("Input image must be 3D or 4D, where the last dimension is the inversion time")
        
        # Get the absolute path of in_path
        in_path = os.path.abspath(in_path)
        path_to_mask = os.path.abspath(self.path_to_mask)
        out = eng.remmiqMT(in_path, path_to_mask, np.array(self.inversion_times), self.delay_time, axis_labels)
        eng.quit()

        out = matlab_array_to_numpy(out)

        # Output_dir
        try:
            output_dir = output_dir.format(software_name = self.software_name)
        except:
            output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        proxy = nib.load(in_path)
        proxy = proxy.slicer[..., 0]

        mask = nib.load(path_to_mask).get_fdata().astype(bool)
        # Check if any of the spatial dimensions is 1
        if 1 in proxy.shape:
            singleton_dims = [i for i, dim in enumerate(proxy.shape) if dim == 1]

        for key, value in out.items():
            fname_out = self.get_output_name(in_path, [key], output_dir)

            # Clip values to the 99 percentile
            # if key == 'T1':
            #     value = np.clip(value, 0, np.percentile(value, 99))

            if len(value.shape) == len(dims):
                if key == 'fitting':
                    value = np.moveaxis(value, 0, -1)
                # value = value[..., 0]

            if key == 'T1':
                value = np.clip(value, 0, np.percentile(value[mask.squeeze()], 99.9))

            # Expand the singleton dimension
            if 1 in proxy.shape:
                value = np.expand_dims(value, axis = singleton_dims)

            nib.save(nib.Nifti1Image(value, proxy.affine), fname_out + '.nii.gz')
            self.generate_json(in_path, fname_out)