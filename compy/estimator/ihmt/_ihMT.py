import json
import os
import re
import subprocess
import numpy as np
import nibabel as nib

from .._base import Estimator
from ...utils import DEFAULT

class ihMT(Estimator):
    """
    Generate ihMT-derived maps outputs from a 4D ihMT dataset.
    (ihMTR,MTRs,MTRd,ihMTRinv,MTRsinv,MTRdinv)

    Parameters
    ----------

    Returns
    -------
    MTRs: 		1 - MTs/MT0
    MTRd: 		1 - MTd/MT0
    ihMTR: 		2 * (MTRd - MTRs)
    MTRsinv: 	MT0 / MTRs - 1
    MTRdinv: 	MT0 / MTRd - 1
    ihMTRinv: 	2 * (MTRdinv - MTRsinv)
    """
    software_name = "CoMPy"
    accepts_mask = True
	
    def __init__(self, ref_idx = None, single_idx = None, dual_idx = None,
                 path_to_mask = ""):
        """
        Parameters
        ----------
        ref_idx : list of int
            Index of the MT reference volume(s) in the 4D input stack, starting from 1. The default is None -> 1.
        single_idx :  list of int
            Index of the MT single volumes in the 4D input stack, starting from 1. The default is None -> 2,4,6,...,N-1.
        dual_idx :  list of int
            Index of the MT dual volumes in the 4D input stack, starting from 1. The default is None -> 3,5,7,...,N.
        path_to_mask : str
            Path to the mask image. The default is "".
        """
        self.ref_idx = ref_idx
        self.single_idx = single_idx
        self.dual_idx = dual_idx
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

    def get_volume_average_or_single(self, proxy, indices):
        """
        If the length of the indices is more than 1, make an average of the volumes.
        Otherwise, return the single volume at the specified index.
        
        Parameters
        ----------
        proxy : nibabel.nifti1.Nifti1Image
            Nifti image.
        indices : list of int
            Indices of the volumes to average.
            
        Returns
        -------
        numpy.ndarray
            Averaged volume or single volume.
        """
        if len(indices) > 1:
            return np.mean([proxy.dataobj[..., idx] for idx in indices], axis=0)
        else:
            return proxy.dataobj[..., indices[0]]

    def apply(self, in_path, output_dir, path_to_mask = ""):
        
        proxy = nib.load(in_path)
        nvols = proxy.shape[-1]
        vol_size = proxy.shape[:-1]
        if nvols < 4:
            raise ValueError("At least 4 volumes are required for ihMT estimation")
        
        if self.path_to_mask == "":
            self.path_to_mask = path_to_mask
        if self.path_to_mask == "":
            raise ValueError("Mask is required for ihMT estimation")
        
        if self.ref_idx is None:
            ref_idx = [1]
        else:
            ref_idx = self.ref_idx

        if self.single_idx is None:
            single_idx = list(range(2, nvols, 2))
        else:
            single_idx = self.single_idx

        if self.dual_idx is None:
            dual_idx = list(range(3, nvols, 2))
        else:
            dual_idx = self.dual_idx

        ref_idx = [idx - 1 for idx in ref_idx]
        single_idx = [idx - 1 for idx in single_idx]
        dual_idx = [idx - 1 for idx in dual_idx]

        # If the length of the indices is more than 1, make an
        # average of the volumes
        ref = self.get_volume_average_or_single(proxy, ref_idx)
        single = self.get_volume_average_or_single(proxy, single_idx)
        dual = self.get_volume_average_or_single(proxy, dual_idx)

        # Apply the mask
        mask = nib.load(self.path_to_mask).get_fdata()
        
        # Calculate the ihMT-derived maps
        MTRs = 1 - single / ref
        MTRd = 1 - dual / ref
        ihMTR = 2 * (MTRd - MTRs)
        MTRsinv = ref / single - 1
        MTRdinv = ref / dual - 1
        ihMTRinv = 2 * (MTRdinv - MTRsinv)

        MTRs = MTRs * mask
        MTRd = MTRd * mask
        ihMTR = ihMTR * mask
        MTRsinv = MTRsinv * mask
        MTRdinv = MTRdinv * mask
        ihMTRinv = ihMTRinv * mask
        
        maps = {'ihMTR': ihMTR, 'MTRs': MTRs, 'MTRd': MTRd,
                'ihMTRinv': ihMTRinv, 'MTRsinv': MTRsinv, 'MTRdinv': MTRdinv
        }
        
        for key, value in maps.items():
            fname_out = self.get_output_name(in_path, [key], output_dir) 
            nib.save(nib.Nifti1Image(value, proxy.affine, proxy.header), fname_out + '.nii.gz')
            self.generate_json([in_path, self.path_to_mask], fname_out)
        
class ihMTSat_RAGE(Estimator):
    software_name = "CoMPy"
    accepts_mask = True

    def __init__(self, T1map, readoutTR, readoutFA, flashNR, sequenceTimeToRepetition,
                 interpulse_delay, n_pulses_per_burst,
                 n_bursts, burst_tr, last_burst_tr, B1map = None,
                 ref_idx = None, single_idx = None, dual_idx = None,
                 path_to_mask = "", xtol = 1e-6, nworkers = 1):
        """
        Estimate ihMTSat-derived maps from a 4D ihMT dataset acquired with a RAGE sequence.
        It requires a T1 map and the parameters of the ihMTSat sequence. B1 map is optional
        and recommended.

        Parameters
        ----------
        T1map : str
            Path to the T1 map.
        readoutTR : float
            Readout TR in miliseconds.
        readoutFA : float
            Readout flip angle in degrees.
        flashNR : int
            Number of FLASH readouts.
        sequenceTimeToRepetition : float
            Sequence TR in miliseconds.
        interpulse_delay : float
            Interpulse delay in miliseconds.
        n_pulses_per_burst : int
            Number of pulses per burst.
        n_bursts : int
            Number of bursts.
        burst_tr : float
            Burst TR (BTR) in miliseconds.
        last_burst_tr : float
            Last burst TR in miliseconds.
        B1map : str
            Path to the B1 map. The default is None.
        ref_idx : list of int
            Index of the MT reference volume(s) in the 4D input stack. The default is None -> 1.
        single_idx :  list of int
            Index of the MT single volumes in the 4D input stack. The default is None -> 2,4,6,...,N-1.
        dual_idx :  list of int
            Index of the MT dual volumes in the 4D input stack. The default is None -> 3,5,7,...,N.
        path_to_mask : str
            Path to the mask image. The default is "".
        xtol : float
            Tolerance for optimization. The default is 1e-6.
        nworkers : int
            Number of workers to use in parallel. The default is 1.
        """
        
        self.T1map = T1map
        self.readoutTR = readoutTR
        self.readoutFA = readoutFA
        self.flashNR = np.uint(flashNR)
        self.sequenceTimeToRepetition = sequenceTimeToRepetition
        self.interpulse_delay = interpulse_delay
        self.n_pulses_per_burst = np.uint(n_pulses_per_burst)
        self.n_bursts = np.uint(n_bursts)
        self.burst_tr = burst_tr
        self.last_burst_tr = last_burst_tr
        self.B1map = B1map
        self.ref_idx = ref_idx
        self.single_idx = single_idx
        self.dual_idx = dual_idx
        self.path_to_mask = path_to_mask
        self.xtol = xtol
        self.nworkers = nworkers

    def generate_json(self, sources, output_name):
        pass

    def apply(self, in_path, output_dir, path_to_mask = ""):
        proxy = nib.load(in_path)
        nvols = proxy.shape[-1]
        vol_size = proxy.shape[:-1]
        if nvols < 4:
            raise ValueError("At least 4 volumes are required for ihMT estimation")
        
        if self.path_to_mask == "":
            self.path_to_mask = path_to_mask
        
        if self.ref_idx is None:
            ref_idx = [1]
        else:
            ref_idx = self.ref_idx
        
        if self.single_idx is None:
            single_idx = list(range(2, nvols, 2))
        else:
            single_idx = self.single_idx

        if self.dual_idx is None:
            dual_idx = list(range(3, nvols, 2))
        else:
            dual_idx = self.dual_idx

        ref_idx_str = ",".join(map(str, ref_idx))
        single_idx_str = ",".join(map(str, single_idx))
        dual_idx_str = ",".join(map(str, dual_idx))

        # Assuming fit_ihMTsat_CLI.py is in the same directory as _ihMT.py
        cli_script_path = os.path.join(DEFAULT.ihMT_proc_dir, "fit_ihMTsat_CLI.py")
        
        output_ihMTsat = self.get_output_name(in_path, ["ihMTSat"], output_dir)
        output_MTdsat = self.get_output_name(in_path, ["MTdsat"], output_dir)
        output_MTssat = self.get_output_name(in_path, ["MTssat"], output_dir)
        output_ihMTsatB1sq = self.get_output_name(in_path, ["ihMTSatB1sq"], output_dir)
        output_MTdsatB1sq = self.get_output_name(in_path, ["MTdsatB1sq"], output_dir)
        output_MTssatB1sq = self.get_output_name(in_path, ["MTssatB1sq"], output_dir)

        # Construct the command as a list
        command = ["python", cli_script_path, in_path, self.T1map, output_ihMTsat + ".nii.gz",
                   f"{self.interpulse_delay},{self.n_pulses_per_burst},{self.n_bursts},{self.burst_tr},{self.last_burst_tr}",
                   f"{self.readoutTR},{self.readoutFA},{self.flashNR},{self.sequenceTimeToRepetition}",
                   "--MTdsat", output_MTdsat + ".nii.gz", "--MTssat", output_MTssat + ".nii.gz", "--MTdsatB1sq", output_MTdsatB1sq + ".nii.gz",
                   "--MTssatB1sq", output_MTssatB1sq + ".nii.gz", "--ihMTsatB1sq", output_ihMTsatB1sq + ".nii.gz",
                   "--R", str(ref_idx_str), "--S", str(single_idx_str), "--D", str(dual_idx_str),
                   "--xtol", str(self.xtol), "--nworkers", str(self.nworkers)]
        
        # If there's a mask path, add it to the command
        if path_to_mask:
            command += ["--path_to_mask", path_to_mask]

        if self.B1map:
            command += ["--B1", self.B1map]
        
        # Execute the command
        result = subprocess.run(command, capture_output=True, text=True)
        
        # Check if the command was successful
        if result.returncode == 0:
            print("fit_ihMTsat_CLI.py ran successfully")
            # print(result.stdout)
        else:
            print("Error running fit_ihMTsat_CLI.py")
            print(result.stderr)

        self.generate_json([in_path, self.T1map, self.B1map], output_ihMTsat)
        self.generate_json([in_path, self.T1map, self.B1map], output_MTdsat)
        self.generate_json([in_path, self.T1map, self.B1map], output_MTssat)
        self.generate_json([in_path, self.T1map, self.B1map], output_ihMTsatB1sq)
        self.generate_json([in_path, self.T1map, self.B1map], output_MTdsatB1sq)
        self.generate_json([in_path, self.T1map, self.B1map], output_MTssatB1sq)
