import os
import pathlib
import glob
import warnings

from . import DEFAULT

def is_substring(substrings, string):
    """ Check if a substring is contained in a string

    Parameters
    ----------
    substring : str or list of str
        Substring to check
    string : str
        String to check

    Returns
    -------
    bool
        True if substring is contained in string
    """
    if type(substrings) == str:
        substrings = [substrings]
        
    return any(substring in string for substring in substrings)

def filename_to_dict(fname):
    """ 
    Decompose a filename into a dictionary with key-value
    pairs <key>-<value>
    
    Parameters
    ----------
    fname : str
        Filename to decompose

    Returns
    --------
    dict_key : dict
        Dictionary with the <key> : <value> pairs
    suffix_list : list of str
        List of the suffix at the end of the filename (Typically the sequence, e.g., MSME)
    """

    current_name = get_file_name(fname, rm_ext = True)
    dict_key = dict(x.split("-") for x in current_name.split("_") if len(x.split('-')) == 2)
    suffix_list = [x for x in current_name.split("_") if len(x.split('-')) == 1]
    return dict_key, suffix_list

def dict_to_filename(dict_key, suffix_list):
    """ Writes a filename ordered according to BIDS entity table order 
    
    Parameters
    ----------
    dict_key : dict
        Dictionary with the <key> : <value> pairs
    suffix_list : list of str
        List of the suffix at the end of the filename (Typically the sequence, e.g., MSME)

    Returns
    --------
    new_name : str
        New filename without extension
    """

    new_name = ""
    for current_key in DEFAULT.entityTableKeys:
        if current_key == "desc":
            continue

        if current_key in dict_key and new_name != '':
            new_name += f"_{current_key}-{dict_key[current_key]}"
        elif current_key in dict_key:
            new_name = f"{current_key}-{dict_key[current_key]}"
        dict_key.pop(current_key, None)

    for current_key in dict_key: # Not included keys in the entity table
        if current_key == "desc":
            continue
        if new_name != '':
            new_name += f"_{current_key}-{dict_key[current_key]}"
        else:
            new_name += f"{current_key}-{dict_key[current_key]}"

    if "desc" in dict_key: # Desc should be the last key
        if new_name != '':
            new_name += f"_desc-{dict_key['desc']}"
        else:
            new_name += f"desc-{dict_key['desc']}"

    new_name += f"_{'_'.join(suffix_list)}"
    return new_name

def rm_extension(fname):
    """ Removes an extension from a filename """
    
    filename = pathlib.Path(fname)
    extensions = "".join(filename.suffixes)
    fname_wo_extension = str(filename).replace(extensions, "")
    return fname_wo_extension

def get_file_name(fname, rm_ext = True):
    """ Returns the objective file from a path """

    _, tail = os.path.split(fname)
    if rm_ext:
        return rm_extension(tail)
    else:
        return tail
    
def group_filenames_by_collection(input_dir, label, entity_links, ext = '.nii.gz'):
    '''
    Return the file collections that match the label (e.g., MESE, T1w, etc.)
    where the only value that can vary is the entity_link (e.g., sub, ses, echo etc.)
    
    Parameters
    ----------
    input_dir : str
        The directory where the files are located.
    label : str
        The label to match.
    entity_link : str or list of str
        The entity that can vary.
    ext : str
        The extension of the files to match.
        
    Returns
    -------
    grouped_filenames : list of list of str
        The list of file collections that match the label.
    '''
    if type(entity_links) is str:
        entity_links = [entity_links]
    
    filenames = sorted(glob.glob(os.path.join(input_dir, f'*{label}{ext}')))
    
    unclassified_files = filenames.copy()
    grouped_filenames = []
      
    # n_unclassified_files = len(unclassified_files)
    # i = 0
    while unclassified_files:
        file_ref = unclassified_files[0]
        dict_key, suffix_list = filename_to_dict(file_ref)
        for entity_link in entity_links:
            dict_key[entity_link] = '*'
        regex = dict_to_filename(dict_key, suffix_list)
       
        group = sorted(glob.glob(os.path.join(input_dir, f'*{regex}{ext}')))

        if group:
            grouped_filenames.append(group)
            unclassified_files = [fname for fname in unclassified_files if fname not in group]
        else:
            warnings.warn(f'Could not classify all files in {input_dir} with label {label} and entity_link {entity_link}')
            group = [file_ref]
            grouped_filenames.append(group)
            unclassified_files = [fname for fname in unclassified_files if fname not in group]


        # if i > n_unclassified_files:
        #     raise ValueError(f'Could not classify all files in {input_dir} with label {label} and entity_link {entity_link}')
        
    return grouped_filenames