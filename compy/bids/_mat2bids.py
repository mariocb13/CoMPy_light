""" 
Set of functions to convert a remmi data dictionary into a BIDS-compliant nifti file and a json file with the metadata. 
It requires the dcm2niix tool to convert the dicom files to nifti and extract the metadata.
The function mat2bids is the main function of this module.
"""

import copy
import os 
import glob
from subprocess import check_output

import nibabel as nib
import numpy as np

from ..utils import DEFAULT
from ..utils import split_axes
from ..utils import dict_to_filename
from ..utils import create_folder_with_timestamp
from ..utils import remove_contents
from .io import save_json, load_json, concatenate_json_files_to_df

def mat2bids(save_dir, remmi_data, decompose_labels, subject, base_dict_key = {}, modality = None, save_complex = False):
    ''' 
    Converts a remmi data dictionary into a BIDS-compliant nifti file and a json file with the metadata.
    
    Parameters
    ----------
    save_dir : str
        Path to the output directory. E.g. '/mnt/c/Users/.../project/sub-01/ses-02/anat/'
    remmi_data : dict
        Remmi data dictionary
    decompose_labels : list
        List of labels to decompose so the remmi data dictionary is split into multiple nifti files
    subject : str
        Subject ID. E.g. '01'
    base_dict_key : dict
        Dictionary with the base for the output filename. It allows to include some desired entities in the filename.
        E.g. {'acq': '01', 'run': '01'}
    modality : str
        Modality of the data. E.g. 'T1w', "MESE"
    custom_label : str
        Custom labels to add to the filename. E.g. 'task-rest'
    save_complex : bool
        If True, the real and imaginary parts of the complex data are saved in separate nifti files.
        If False, the magnitude of the complex data is saved in a single nifti file.
    '''
    base_dict_key.update({'sub': subject})
    labels_acq = remmi_data['labels']
    if isinstance(labels_acq, np.ndarray):
        labels_acq = labels_acq.tolist()
    spath = remmi_data['spath']
    exp = int(remmi_data['exps'])

    if ("NR" in decompose_labels) and ("NR" not in labels_acq):
        decompose_labels.pop(decompose_labels.index("NR"))
        
    decompose_idx = [labels_acq.index(label) for label in decompose_labels]
    decompose_labels = [DEFAULT.remmiLabels2bids[label] for label in decompose_labels] # Translate labels remmi 2 bids
    
    if len(decompose_idx) == 0:
        list_volumes = [remmi_data['img']]
    else:
        list_volumes = split_axes(remmi_data['img'], decompose_idx)
    list_keys = _assign_dict_keys(list_volumes, decompose_labels)
    
    list_volumes = _flatten_list(list_volumes)
    list_keys = _flatten_list(list_keys)
    
    # TODO: Also update the default sidecar parameters to: REMMI reconstruction & mandatory labels according
    # to the modality in the BIDS specification.
    nib_hdr, json_dict, variable_dict = _get_metadata(spath, exp)

    # Update the voxel size for the header and the json file
    acq_dims = nib_hdr["dim"][1:4]
    recon_dims = np.array(np.shape(np.squeeze(list_volumes[0])))
    if (len(acq_dims) == len(recon_dims)) and (np.any(acq_dims != recon_dims)):
        print(f"WARNING: The reconstructed image size ({recon_dims}) is different from the acquisition size ({acq_dims}).")
        print("The reconstructed image size will be used to update the voxel size.")
        nib_hdr["dim"][1:4] = recon_dims
        nib_hdr["pixdim"][1:4] = nib_hdr["pixdim"][1:4] * (acq_dims / recon_dims)
        json_dict["ReconMatrixPE"] = nib_hdr["pixdim"][1] * (acq_dims[1] / recon_dims[1]) # Value of PE1 - I assume is the dim 1
        json_dict["SliceThickness"] = nib_hdr["pixdim"][2] * (acq_dims[2] / recon_dims[2]) # Value of NS - I assume is the dim 2

    for idx, (data, keys) in enumerate(zip(list_volumes, list_keys)):
        base_dict_key_cp = copy.deepcopy(base_dict_key)
        # Save real and imaginary parts
        fname_magnitude = _get_output_name(save_dir, base_dict_key_cp, keys, label = modality)
        base_dict_key_cp.update({'part': 'real'})
        fname_real = _get_output_name(save_dir, base_dict_key_cp, keys, label = modality)
        fname_imag = fname_real.replace('real', 'imag')
        
        if 'echo' in keys.keys() and variable_dict:
            json_dict['EchoTime'] = variable_dict['EchoTime'][variable_dict['AcquisitionNumber'].index(int(keys['echo']))]

        if modality in ["MTIR", "IR"]:
            json_dict["InversionTime"] = remmi_data['pars']['ti'][idx]
            json_dict["DelayTime"] = remmi_data['pars']['td']

        # Variable to indicate the meaning of each dimension
        labels_acq_aux = copy.deepcopy(labels_acq)
        [labels_acq_aux.pop(j-i) for i, j in enumerate(decompose_idx)]
        json_dict['AxisLabels'] = labels_acq_aux

        # Real, imaginary or magnitude?
        if save_complex:
            _save_nifti(np.squeeze(np.real(data)), nib_hdr, f"{fname_real}.nii.gz")
            _save_nifti(np.squeeze(np.imag(data)), nib_hdr, f"{fname_imag}.nii.gz")
            _save_sidecar(json_dict, f"{fname_real}.json")
            _save_sidecar(json_dict, f"{fname_imag}.json")
        else:
            _save_nifti(np.squeeze(np.abs(data)), nib_hdr, f"{fname_magnitude}.nii.gz")
            _save_sidecar(json_dict, f"{fname_magnitude}.json")
        
    remove_contents(DEFAULT.raw_dir)
    
## Output files
def _save_nifti(data, header, fname):
    nib.Nifti1Image(data, affine = None, header = header).to_filename(fname)

def _save_sidecar(json_dict, fname):
    save_json(json_dict, fname)

# Handle metadata
def _get_voxel_size_origin(remmi_data, volume_shape):
    '''DEPRECATED'''
    pars = remmi_data['pars']
    fov = np.squeeze(pars['fov'])
    
    origin_dict = {'RO': np.squeeze(pars['acqpars']['ACQ_read_offset'])[0],
                   'PE1': np.squeeze(pars['acqpars']['ACQ_phase1_offset'])[0],
                   'PE2': np.squeeze(pars['acqpars']['ACQ_phase2_offset'])[0],
                   'NS': np.squeeze(pars['acqpars']['ACQ_slice_offset'])[0]}
    
    if len(fov) == 2 and len(volume_shape) == 2: # 2D K-space -> 2D volume
        slice_thickness = pars['acqpars']['ACQ_slice_thick']
    elif len(fov) == 2 and len(volume_shape) == 3: # 2D K-space -> 3D volume
        slice_thickness = pars['acqpars']['ACQ_slice_thick']
        voxel_size = np.r_[fov/volume_shape[0:2], slice_thickness]
    elif len(fov) == 3 and len(volume_shape) == 3: # 3D K-space -> 3D volume
        voxel_size = fov/volume_shape
    
    origin = [origin_dict[key] for key in remmi_data['labels'] if key in origin_dict.keys()]
    
    return voxel_size, origin

def _get_metadata(spath, exp):
    '''
    Uses dcm2niix to convert the dicom files to nifti and extract the metadata.
    Input data is in spath/exp/
    
    Parameters
    ----------
    spath : str
        Path to the subject folder. e.g. '\\dcmDir\\MO953_1_1_20230213_080621\\'
    exp : int or str
        Experiment number. e.g. 1
    
    Returns
    -------
    nib_hdr : nibabel.nifti1.Nifti1Header
        Nifti header
    json_dict : dict
        Dictionary with the metadata
    variable_dict : dict
        Dictionary with the variables that change between the different volumes reconstructed
        by dcm2niix. E.g., the echo time.
    '''
    outdir = create_folder_with_timestamp(DEFAULT.raw_dir)
    cmd = f"dcm2niix -z y -f %p_%t_%s -o {outdir} {os.path.join(spath, str(exp))}"
    
    try: # There is sometimes an error bc not all the files can be converted to nifti (par files). But still works.
        calling_output = check_output(cmd, shell=True) # TODO: Check if this works in Windows
    except:
        pass 
    
    dcm2niix_nifti = sorted(glob.glob(os.path.join(outdir, "*.nii.gz")))
    nib_hdr = nib.load(dcm2niix_nifti[0]).header

    # If there are more than one nifti file, we dont know which sidecar to use. 
    # This is the case of multi-echo data, where there are multiple nifti files.
    if len(dcm2niix_nifti) > 1:
        dcm2niix_nifti = [txt.replace(".nii.gz", ".json") for txt in dcm2niix_nifti]
        df = concatenate_json_files_to_df(dcm2niix_nifti)
        
        # Get columns name that are constant
        columns_constant = df.loc[:, (df == df.iloc[0]).all()].columns
        json_dict = df.loc[0, columns_constant].to_dict()
        
        # Get columns name that are variable
        columns_var = df.loc[:, (df != df.iloc[0]).any()].columns
        variable_dict = df.loc[:, columns_var].to_dict(orient = 'list')

        # If there is a key in variable dict that is not 'EchoTime', raise a warning
        if not all([key in ['EchoTime', 'AcquisitionNumber'] for key in variable_dict.keys()]):
            print(f"WARNING: dcm2niix reconstructed different volumes where the difference is not 'EchoTime'. This case has not been evaluated. Unknown keys: {variable_dict.keys()}.")
    else:
        json_dict = load_json(dcm2niix_nifti[0].replace(".nii.gz", ".json"))
        variable_dict = None
    
    return nib_hdr, json_dict, variable_dict

## Name of the output file
def _assign_dict_keys(data, levels):
    """
    The function takes a nested list of numpy arrays and a list of strings representing the meaning of each level,
    and returns the nested list with the assigned strings, in a dict with format of <level> : <count>.

    Parameters
    ----------
    data : List[Any]
        The input nested list of numpy arrays.
    levels : List of str
        A list of strings representing the meaning of each level of the nested list.

    Returns
    -------
    List[Any]
        The nested list with the assigned strings, in the format of dict keys <level> : <count>.

    Example:
    >>> data = [[np.array([1, 2, 3]), np.array([4, 5, 6])], [np.array([7, 8, 9]), np.array([10, 11, 12])]]
    >>> levels = ["inv", "run"]
    >>> assign_strings(data, levels)
    [[{'inv': '01', 'run': '01'}, {'inv': '01', 'run': '02'}], [{'inv': '02', 'run': '01'}, {'inv': '02', 'run': '02'}]]
    """
    
    def nested_iteration(data, levels, level_count, level_dict_key):
        for i, item in enumerate(data):
            if isinstance(item, np.ndarray):
                level_dict_key[levels[level_count]] = str(i+1).zfill(2)
                data[i] = copy.deepcopy(level_dict_key)
            elif isinstance(item, list):
                level_dict_key[levels[level_count]] = str(i+1).zfill(2)
                nested_iteration(item, levels, level_count+1, copy.deepcopy(level_dict_key))
        return data
    
    if not levels: # Empty list case (There are not entities inside the NIFTI file)
        return [{}]
    
    data = copy.deepcopy(data)
    data = nested_iteration(data, levels, 0, {})
    return data
    
def _flatten_list(list_of_lists):
    '''Flatten a list of lists into a single list'''
    if type(list_of_lists[0]) is not list:
        return list_of_lists
    else:
        new_list = []
        [new_list.extend(a) for a in list_of_lists]
        return _flatten_list(new_list)
    
def _get_output_name(output_dir, base_dict_key, output_dict_key = None, label = None):
    '''Generate the output name of the file'''
    dict_entity = copy.deepcopy(base_dict_key)
    suffix_list = [label]
    
    if output_dict_key != None:
        for key in output_dict_key.keys():
            if key not in DEFAULT.entityTableKeys:
                print(f'Input key {key} is not recognized. \n Possible values are {DEFAULT.entityTableKeys}')
                continue
            dict_entity[key] = output_dict_key[key] # Example of keys "desc", "run"
    
    output_name = dict_to_filename(dict_entity, suffix_list)

    return os.path.join(output_dir, output_name)