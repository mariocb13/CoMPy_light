import os
import glob
import pandas as pd
from pydicom import dcmread

from ...utils import DEFAULT

def get_current_subject(dicom_dir):
    '''Reads a dcm file a retrieves the subject from the metadata'''
    dcm_example = glob.glob(os.path.join(dicom_dir, "**", "*.dcm"), recursive=True)[0] # Not really efficient
    subject = dcmread(dcm_example)[0x0010, 0x0010].value
    return subject

def update_participants_database(logn, project, dicom_dir, overwrite_values = {}):
    ''' Generates/Updates a csv with participants information and assigns an index (log number, subject, index)
    
    Parameters
    ----------
    logn : str
        Log number of the study.
    project : str
        Name of the project.
    dicom_dir : str
        Path to the dicom folder.
    overwrite_values : dict, optional
        Dictionary with the values to overwrite. The default is {}. E.g., {'session': 2}
    '''

    subjects_map = os.path.join(DEFAULT.data_dir, project, 'participants.csv')
    subject = get_current_subject(dicom_dir)

    if 'subject' in overwrite_values.keys():
        subject = overwrite_values['subject']
        del overwrite_values['subject']
    
    if os.path.exists(subjects_map):
        df = pd.read_csv(subjects_map)

        # Check if the log number exists
        if logn in df['log'].to_list():
            print(f'Log {logn} is already registered!')
            return
            
        # Check if the subject is already registered
        if subject in df['subject'].to_list():
            idx = df.loc[df['subject'] == subject, 'idx'].iat[0]
            session = df.loc[df['subject'] == subject, 'session'].iat[-1]
            new_row = {'log': [logn], 'subject': [subject], 'idx': [idx], 'session': [session + 1]}
        else:
            new_row = {'log': [logn], 'subject': [subject], 'idx': [df['idx'].max() + 1], 'session': [1]}

    else:
        df = pd.DataFrame(columns=['log', 'subject', 'idx', 'session'])
        new_row = {'log': [logn], 'subject': [subject], 'idx': 1, 'session': 1}
        
    if overwrite_values != {}:
        for key, value in overwrite_values.items():
            if key in df.columns:
                new_row[key] = value
            
    new_row = pd.DataFrame(data = new_row)
    df = pd.concat([df, new_row], axis = 0, ignore_index=True)
    df.to_csv(subjects_map, index = False)

    # This was some code to loop over the value for filling missing values
    # modified = np.zeros((len(df),)).astype(int)
    # if ('idx' not in df.columns) or (df['idx'].isnull().all()):
    #     map = {df['subject'][0]: 1}
    # else:
    #     map = dict(zip(df.log, df.idx))

    # for idx, sub in enumerate(df['subject']):
    #     if (sub not in list(map.keys())) or (map[sub] is None):
    #         map[sub] = max(list(map.values())) + 1
    #     modified[idx] = map[sub]

def logn_to_metafield(logn, project, field = 'idx', zfill = False):
    '''
    Returns a metafield from the participant database from a log number

    Parameters
    ------------
    logn : str
        Log number
    project : str
        Project name
    field : str
        Field name
    zfill : bool
        If true, adds 2 zeros (0) at the beginning of the string
        before returning it. Default False.
    '''

    subjects_map = os.path.join(DEFAULT.data_dir, project, 'participants.csv')
    df = pd.read_csv(subjects_map)
    metafield = df.loc[df['log'] == logn, field].to_numpy()[0]

    if zfill:
        metafield_str = str(metafield).zfill(2)
    return metafield_str

def prepare_subject_tree(participant, project = "project", data_types = None, session = None):
    '''
    Generates the necessary folder structure for processing a single subject
    The generated folders are: 
     - data/nobackup/raw/                              # Output NIFTI/JSON files from dcm2bids
     - data/nobackup/sub_{participant}/*               # Preprocessing temporal files
     - data/{project}/sub_{participant}/data_type/     # NIFTI/JSON files from the acquired data with the proper naming
     - data/{project}/derivatives/                     # Derivatives and quantitative maps 

    *Root defined in ..utils.DEFAULT

    Parameters
    ----------
    participant : str
        Label of your participant
    project : str
        Project name
    data_types : list of str
        Output of data types "anat", "dwi", "func", "perf", etc
    session : str or None
        If different to None, it includes the session inside each subject folder
    '''

    if session == None:
        study_folder = os.path.join(f"sub-{participant}") 
    else:
        study_folder = os.path.join(f"sub-{participant}", f"ses-{session}")  

    if data_types == None:
        data_types = ["anat"]

    raw_dir = os.path.join(DEFAULT.raw_dir) # The subject is created automatically by dicom2bids
    if not os.path.exists(raw_dir):
        os.makedirs(raw_dir)

    # preprocessing_dir = os.path.join(DEFAULT.preprocessing_dir, study_folder)
    # if not os.path.exists(preprocessing_dir):
    #     os.makedirs(preprocessing_dir)
    
    project_dir = os.path.join(DEFAULT.data_dir, project, study_folder)
    
    for data_type in data_types:
        if not os.path.exists(os.path.join(project_dir, data_type)):
            os.makedirs(os.path.join(project_dir, data_type))

    derivatives_dir = os.path.join(DEFAULT.data_dir, project, "derivatives")
    if not os.path.exists(derivatives_dir):
        os.makedirs(derivatives_dir)