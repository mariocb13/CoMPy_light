"""
Python wrapper for the matlab.remmi.recon module.
"""
import matlab.engine
from ..utils import DEFAULT, matlab_array_to_numpy

def recon_wrapper(dicom_dir, log_number, config, apodize_fn=None, matrix_size=None):
    """ Wrapper for the matlab.remmi.recon module. """
    
    eng = matlab.engine.start_matlab("-nodisplay -nosplash -nodesktop")
    eng.cd(DEFAULT.matlab_dir)
    
    # There are probably better ways to do this.
    if (apodize_fn) and (matrix_size): 
        images = eng.reconPipeline(dicom_dir, log_number, config, "apodize_fn", apodize_fn, "matrix_size", matrix_size, nargout=1)
    elif (apodize_fn) and (matrix_size is None):
        images = eng.reconPipeline(dicom_dir, log_number, config, "apodize_fn", apodize_fn, nargout=1)
    elif (apodize_fn is None) and (matrix_size):
        images = eng.reconPipeline(dicom_dir, log_number, config, "matrix_size", matrix_size, nargout=1)
    else:
        images = eng.reconPipeline(dicom_dir, log_number, config, nargout=1)
        
    eng.quit()
    
    images_py = matlab_array_to_numpy(images)
    return images_py
    
def recon_wrapperV2(dicom_dir, subject, protocolName, apodize_fn=None, matrix_size=None):
    """ Wrapper for the matlab.remmi.recon module. Uses protocolName instead of config file.
    
    Parameters
    ----------
    dicom_dir : str
        Path to the directory containing the dicom files.
    subject : str
        Subject ID.
    protocolName : str
        Name of the protocol. This is the name (or part of) of the protocol in the Bruker scanner.
    apodize_fn : str, optional
        A string containing the apodization function. The default is None.
    matrix_size : int, optional
        The size of the matrix. The default is None.
    """
    
    eng = matlab.engine.start_matlab()
    eng.cd(DEFAULT.matlab_dir)
    
    # There are probably better ways to do this.
    if (apodize_fn) and (matrix_size): 
        images = eng.reconPipelineV2(dicom_dir, subject, protocolName, "apodize_fn", apodize_fn, "matrix_size", matrix_size, nargout=1)
    elif (apodize_fn) and (matrix_size is None):
        images = eng.reconPipelineV2(dicom_dir, subject, protocolName, "apodize_fn", apodize_fn, nargout=1)
    elif (apodize_fn is None) and (matrix_size):
        images = eng.reconPipelineV2(dicom_dir, subject, protocolName, "matrix_size", matrix_size, nargout=1)
    else:
        images = eng.reconPipelineV2(dicom_dir, subject, protocolName, nargout=1)
        
    eng.quit()
    
    images_py = matlab_array_to_numpy(images)
    return images_py
    


