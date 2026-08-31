import os
import SimpleITK as sitk

# NIFTI loading and saving
def load_nifti(file_name):
    """
    Load nifti volume
    
    Parameters
    ----------
    file_name : str
        Path to nifti file
        
    Returns
    -------
    volume : np.ndarray
        3D-ndarray of the nifti volume
        
    """
    volume = sitk.GetArrayFromImage(sitk.ReadImage(file_name))
    return volume

def save_nifti(volume, file_name, voxel_size=[1, 1, 1], origin = None):
    """
    Saves a 3D-ndarray as a nifti volume
    
    Parameters
    ----------
    volume : np.ndarray
        3D-ndarray of the nifti volume
    file_name : str
        Path to nifti file
    voxel_size : list or np.ndarray
        Voxel size
    origin : list or np.ndarray
        Origin of the volume in mm
    """
    
    dir_name = os.path.dirname(file_name)
    if not os.path.isdir(dir_name):
        os.mkdir(dir_name)

    vol_sitk = sitk.GetImageFromArray(volume)
    vol_sitk.SetSpacing(voxel_size)
    if origin:
        vol_sitk.SetOrigin(origin)
    else:
        vol_sitk.SetOrigin((round(vol_sitk.GetWidth()/2), round(vol_sitk.GetHeight()/2), round(vol_sitk.GetDepth()/2)))
    
    sitk.WriteImage(vol_sitk,file_name)
    
