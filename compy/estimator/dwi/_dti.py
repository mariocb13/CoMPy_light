import os
import json

import numpy as np
import nibabel as nib
import dipy.reconst.dti as dti
from dipy.core.gradients import gradient_table

from ...utils import DEFAULT
from .._base import Estimator


class DTI_dipy(Estimator):

    software_name = "dipy"
    accepts_mask = True

    def __init__(self, path_to_mask = ""):
        self.path_to_mask = path_to_mask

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

        metadata = {
            'Sources' : paths,
            'EstimationSoftware': "dipy",
            }
        
        outfile = output_name + '.json'
        with open(outfile, "w") as f:
            json.dump(metadata, f, indent = 4)

    def apply(self, in_path_data, in_path_bval, in_path_bvec, output_dir, path_to_mask = "", bval_floor = None):
        '''
        
        Parameters
        ----------
        in_path_data : str
            Path to the input data.
        in_path_bval : str
            Path to the bval file.
        in_path_bvec : str
            Path to the bvec file.
        output_dir : str
            Path to the output directory.
        path_to_mask : str, optional
            Path to the mask. The default is "".
        bval_floor : float, optional
            Minimum b-value. If the bvalue is less than this value, it will be set to 0.
            It is used to identify the b0s. The default is None.
        '''
        if self.path_to_mask == "":
            self.path_to_mask = path_to_mask
        if self.path_to_mask == "":
            raise ValueError("No mask provided")

        output_dir = output_dir.format(software_name=self.software_name)
        os.makedirs(output_dir, exist_ok=True)
        
        proxy_data = nib.load(in_path_data)
        bvals = np.loadtxt(in_path_bval)
        bvecs = np.loadtxt(in_path_bvec)
        if bval_floor is not None:
            bvals = np.where(bvals < bval_floor, 0, bvals)
        gtab  = gradient_table(bvals, bvecs)

        data = proxy_data.get_fdata()
        mask = nib.load(self.path_to_mask).get_fdata()
        mask = np.where(mask > 0, 1, 0)
        mask = mask.astype(bool)

        tenmodel = dti.TensorModel(gtab)
        tenfit   = tenmodel.fit(data, mask)

        outImg    = nib.Nifti1Image(np.clip(tenfit.fa,0,1), None, proxy_data.header)
        fname_out = self.get_output_name(in_path_data, ["FAmap"], output_dir) 
        nib.save(outImg, fname_out + '.nii.gz')
        self.generate_json(in_path_data, fname_out)

        # Color FA map
        outImg    = nib.Nifti1Image(tenfit.color_fa, None, proxy_data.header)
        fname_out = self.get_output_name(in_path_data, ["FAmap", "color"], output_dir) 
        nib.save(outImg, fname_out + '.nii.gz')
        self.generate_json(in_path_data, fname_out)

        outImg    = nib.Nifti1Image(np.clip(tenfit.md,0,0.0032), None, proxy_data.header)
        fname_out = self.get_output_name(in_path_data, ["MDmap"], output_dir)
        nib.save(outImg, fname_out + '.nii.gz')
        self.generate_json(in_path_data, fname_out)

        outImg    = nib.Nifti1Image(np.clip(tenfit.ad,0,0.0032), None, proxy_data.header)
        fname_out = self.get_output_name(in_path_data, ["ADmap"], output_dir)
        nib.save(outImg, fname_out + '.nii.gz')
        self.generate_json(in_path_data, fname_out)

        outImg    = nib.Nifti1Image(np.clip(tenfit.rd,0,0.0032), None, proxy_data.header)
        fname_out = self.get_output_name(in_path_data, ["RDmap"], output_dir)
        nib.save(outImg, fname_out + '.nii.gz')
        self.generate_json(in_path_data, fname_out)

        outImg    = nib.Nifti1Image(tenfit.evals[..., 0], None, proxy_data.header)
        fname_out = self.get_output_name(in_path_data, ["first_eigval"], output_dir)
        nib.save(outImg, fname_out + '.nii.gz')
        self.generate_json(in_path_data, fname_out)

        outImg    = nib.Nifti1Image(tenfit.evecs[..., 0], None, proxy_data.header)
        fname_out = self.get_output_name(in_path_data, ["first_eigvec"], output_dir)
        nib.save(outImg, fname_out + '.nii.gz')
        self.generate_json(in_path_data, fname_out)



