import importlib.util
import numpy as np

__all__ = ['matlab_array_to_numpy']

def matlab_array_to_numpy(matlab_dict):
    
    """
    Casts a matlab arrays in a dictionary to a python array
    
    Parameters
    ----------
    matlab_dict : dict
        A dictionary containing matlab arrays.
    """
    # matlab_dict_copy = matlab_dict.copy()
    
    if importlib.util.find_spec("matlab.engine"):
        import matlab
        for key in matlab_dict:
            if isinstance(matlab_dict[key], dict):
                matlab_dict[key] = matlab_array_to_numpy(matlab_dict[key])
            elif isinstance(matlab_dict[key], matlab.double):
                matlab_dict[key] = np.asarray(matlab_dict[key])
            elif isinstance(matlab_dict[key], list):
                new_list = []
                for item in matlab_dict[key]:
                    if isinstance(item, matlab.double):
                        new_list.append(np.asarray(item))
                    elif isinstance(item, dict):
                        new_list.append(matlab_array_to_numpy(item))
                    else:
                        new_list.append(item)
                matlab_dict[key] = new_list
                
        return matlab_dict
    else:
        Warning("Matlab engine not found. Returning empty dictionary.")
        return {}