'''
Module to handle metadata for the toolbox. 
Principally, csv and json files.
'''

import json
import pandas as pd
    
def load_json(filename):
    '''
    Load a json file.

    Parameters
    ----------
    filename : str
        Path to the json file

    Returns
    -------
    data : dict
        Dictionary with the json file content
    '''
    
    with open(filename) as f:
        data = json.load(f)
    return data

def save_json(fmetadata, output_name):
    '''
    Generate a json file with the metadata of the file.

    Parameters
    ----------
    fmetadata : dict
        Dictionary with the metadata of the file
    output_name : str
        Output name of the json file
    '''
    
    with open(output_name, 'w') as f:
        json.dump(fmetadata, f, indent=4)
        
def generate_derivates_json(sources, parameters_sw = None, parameters_constant = None, parameters_vary = None, output_name = None):
    '''
    Generate the JSON sidecar to a derivative file.
    It is inspired by the BIDS Derivatives specification:
    https://bids-specification.readthedocs.io/en/stable/appendices/qmri.html
    
    Parameters
    ----------
    sources : list of str
        List of the source files
    parameters_sw : dict, optional
        Dictionary of the parameter injected by the software/pipeline.
        e.g, "EstimationPaper", "EstimationAlgorithm", "Units"
    parameters_constant : dict, optional
        Dictionary of the parameters that are constant across files in the (parent) file collection
    parameters_vary : dict, optional
        Dictionary of the relevant parameters that vary across the linking entity of the (parent) file collection
    output_name : str, optional
        Output path of the json file. If None, the json file is not saved.
        
    Returns
    -------
    output_sidecar : dict
        Dictionary with the json file content.
    '''
    output_sidecar = {}
    
    output_sidecar['Sources'] = sources
    
    if parameters_sw:
        for key, value in parameters_sw.items():
            output_sidecar[key] = value
    
    if parameters_constant:
        for key, value in parameters_constant.items():
            output_sidecar[key] = value
    
    if parameters_vary:
        for key, value in parameters_vary.items():
            output_sidecar[key] = value
    
    if output_name:
        save_json(output_sidecar, output_name)
    
    return output_sidecar

def concatenate_json_files_to_df(filenames):
    '''
    Concatenate json files to a pandas DataFrame.

    Parameters
    ----------
    filenames : list of str
        List of the json files to be concatenated
        
    Returns
    -------
    df : pandas.DataFrame
        Dataframe with the content of the json files
    '''


    data = []
    for filename in filenames:
        with open(filename) as f:
            d = json.load(f)
            data.append(d)

    df = pd.DataFrame(data) # pd.json_normalize(dict)
    return df

def concatenate_json_files_to_csv(filenames, output_name):
    '''
    Concatenate json files to a csv file.

    Parameters
    ----------
    filenames : list of str
        List of the json files to be concatenated
    output_name : str
        Output name of the csv file
        
    Returns
    -------
    df : pandas.DataFrame
        Dataframe with the content of the json files
    '''


    df = concatenate_json_files_to_df(filenames)
    df.to_csv(output_name, index=False)
    
    return df
    
        
