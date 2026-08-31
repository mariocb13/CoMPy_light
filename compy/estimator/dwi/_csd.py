import os
import json

import numpy as np
import nibabel as nib
import dipy.reconst.dti as dti
from dipy.core.gradients import gradient_table
from dipy.data import default_sphere

from dipy.reconst.csdeconv import (
    ConstrainedSphericalDeconvModel,
    auto_response_ssst,
    mask_for_response_ssst,
    recursive_response,
    response_from_mask_ssst,
)

from dipy.sims.voxel import single_tensor_odf

from ...utils import DEFAULT
from .._base import Estimator


class csd_dipy(Estimator):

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
        
    def get_dipy_to_mrtrix_permutation(sh_order):
        from dipy.reconst.shm import sph_harm_ind_list

        m,l = sph_harm_ind_list(sh_order)
        basis_indices = list(zip(l,m)) # dipy basis ordering
        basis_indices_permuted = list(zip(l,-m)) # mrtrix basis ordering
        permutation = [basis_indices.index(basis_indices_permuted[i]) for i in range(len(basis_indices))]
        return permutation

    def apply(self, in_path_data, in_path_bval, in_path_bvec, output_dir, path_to_mask = "",
              bval_floor = None, save_mrtrix_fod = False, save_peaks_from_model = False,
              return_response = False):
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
            Path to the white matter mask. The default is "".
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

        response, ratio = auto_response_ssst(gtab, data, roi_radii=10, fa_thr=0.7)
        mask = mask_for_response_ssst(gtab, data, roi_radii=10, fa_thr=0.1)

        # tenmodel = dti.TensorModel(gtab)
        # tenfit   = tenmodel.fit(data, mask)

        # Calculate the wm response function
        response = recursive_response(
            gtab,
            data,
            mask=mask,
            sh_order=8,
            peak_thr=0.01,
            init_fa=0.08,
            init_trace=0.0021,
            iter=8,
            convergence=0.001,
            parallel=True,
            num_processes=2,
        )

        csd_model = ConstrainedSphericalDeconvModel(gtab, response)
        csd_fit = csd_model.fit(data)

        # FODs
        cds_shm_coeffs = csd_fit.shm_coeff

        if save_mrtrix_fod:
            permutation = self.get_dipy_to_mrtrix_permutation(cds_shm_coeffs.shape[-1])
            cds_shm_coeffs = cds_shm_coeffs[..., permutation]

        outImg = nib.Nifti1Image(cds_shm_coeffs, proxy_data.affine, proxy_data.header)
        fname_out = self.get_output_name(in_path_data, ["FODmap"], output_dir)
        nib.save(outImg, fname_out + '.nii.gz')
        self.generate_json(in_path_data, fname_out)

        # Save peaks from model if save_peaks_from_model:
        if save_peaks_from_model:
            from dipy.direction import peaks_from_model

            csd_peaks = peaks_from_model(
                model=csd_model,
                data=data,
                sphere=default_sphere,
                relative_peak_threshold=0.5,
                min_separation_angle=25,
                parallel=True,
                num_processes=2,
            )

        return response if return_response else None
