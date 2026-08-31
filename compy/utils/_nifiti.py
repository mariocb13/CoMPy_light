import nibabel as nib
import numpy as np

def stack_nifti_files(fnames, out_fname):
    """
    Stack several nifti files into a single one.
    
    Parameters
    ----------
    fnames : list
        A list of nifti files to concatenate.
    out_fname : str
        The full path to the output file.
        
    Returns
    -------
    None
    """
    
    proxies = [nib.load(fname) for fname in fnames]
    if len(proxies) > 1:
        data = np.stack([np.asanyarray(img.dataobj) for img in proxies], axis=-1)
        # affine = proxies[0].affine
        hdr = proxies[0].header
        nib.save(nib.Nifti1Image(data, None, hdr), out_fname)
    elif len(proxies) == 1:
        nib.save(proxies[0], out_fname)

def concatenate_nifti_files(fnames, out_fname, axis):
    """
    Concatenate several nifti files into a single one.
    
    Parameters
    ----------
    fnames : list
        A list of nifti files to concatenate.
    out_fname : str
        The full path to the output file.
    axis : int
        The axis along which to concatenate the files.
        
    Returns
    -------
    None
    """
    
    proxies = [nib.load(fname) for fname in fnames]
    data = np.concatenate([np.asanyarray(img.dataobj) for img in proxies], axis=axis)
    # affine = proxies[0].affine
    hdr = proxies[0].header

    nib.save(nib.Nifti1Image(data, None, hdr), out_fname)