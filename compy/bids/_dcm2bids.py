''' 
Modified functions from brkRaw. BrkRaw is a python package that converts Bruker MRI data to BIDS format. 
The original functions are modified to handle remmi toolbox acquisition data.

Some other functions at external/brkraw/ have been also modified.
'''

import os
import re

import numpy as np
import pandas as pd

# To be able to run from the IDE - They can be removed when my BrkRaw is installed
from ..external.brkraw.scripts.brkraw import assignDataType, cleanSessionID, cleanSubjectID, is_localizer
from ..external.brkraw.scripts.brkraw import completeFieldsCreateFolders, generateModalityAgnosticFiles, override_header
from ..external.brkraw.lib.errors import InvalidApproach, FileNotValidError, ValueConflictInField
from ..external.brkraw.lib.loader import BrukerLoader
from ..external.brkraw.lib.utils import build_bids_json, bids_validation, set_rescale, mkdir

_supporting_bids_ver = '1.2.2'

def bids_helper(input, output, json = True, format = "csv"):
    """
    Generate a BIDS template from a Bruker raw dataset. 
    It also creates a JSON syntax template for parsing the BIDS required metadata.
    Adapted from brkraw/scripts/mrkraw.py

    Parameters
    ----------
    input : str
        The path to the input Bruker raw dataset.
    output : str
        The path to the output BIDS datasheet.
    json : bool
        If True, it creates a JSON syntax template for parsing the BIDS required metadata.
        Default is True.
    format : str
        The format of the output datasheet. It can be 'csv', 'tsv' or 'xlsx'.
        Default is 'csv'.
    """
    path = os.path.abspath(input)
    ds_output = os.path.abspath(output)
    make_json = json

    # [220202] for back compatibility
    ds_fname, ds_output_ext = os.path.splitext(ds_output)
    if ds_output_ext in ['.xlsx', '.csv', '.tsv']:
        ds_format = ds_output_ext[1:]
    else:
        ds_format = format

    # [220202] make compatible with csv, tsv and xlsx
    os.makedirs(os.path.dirname(ds_output), exist_ok=True)
    output = '{}.{}'.format(ds_output, ds_format) 

    Headers = ['RawData', 'SubjID', 'SessID', 'ScanID', 'RecoID', 'DataType',
                'task', 'acq', 'ce', 'rec', 'dir', 'run', 'desc', 'modality', 'Start', 'End']
    df = pd.DataFrame(columns=Headers)

    # if the path directly contains scan files for one participant
    if 'subject' in os.listdir(path):
        dNames = ['']
    else:         # old way, when you run against the parent folder (which contains one or more scan folder).
        dNames = sorted(os.listdir(path))

    for dname in dNames:
        dpath = os.path.join(path, dname)

        try:
            dset = BrukerLoader(dpath)
        except:
            dset = None

        if dset != None:
            if dset.is_pvdataset:
                pvobj = dset.pvobj

                rawdata = pvobj.path
                subj_id = pvobj.subj_id

                # make subj_id bids appropriate
                subj_id = cleanSubjectID(subj_id)
                
                sess_id = pvobj.session_id

                # make sess_id bids appropriate
                sess_id = cleanSessionID(sess_id)

                for scan_id, recos in pvobj.avail_reco_id.items():
                    for reco_id in recos:
                        visu_pars = dset.get_visu_pars(scan_id, reco_id)
                        if dset._get_dim_info(visu_pars)[1] == 'spatial_only':
                            
                            if not is_localizer(dset, scan_id, reco_id):
                                method = dset.get_method(scan_id).parameters['Method']

                                datatype = assignDataType(method)

                                item = dict(zip(Headers, [rawdata, subj_id, sess_id, scan_id, reco_id, datatype]))
                                if datatype == 'fmap':
                                    for m, s, e in [['fieldmap', 0, 1], ['magnitude', 1, 2]]:
                                        item['modality'] = m
                                        item['Start'] = s
                                        item['End'] = e
                                        df = pd.concat([df, pd.DataFrame([item])], ignore_index=True)
                                elif datatype == 'dwi':
                                    item['modality'] = 'dwi'
                                    df = pd.concat([df, pd.DataFrame([item])], ignore_index=True)
                                elif datatype == 'anat' and re.search('MSME', method, re.IGNORECASE):
                                    item['modality'] = 'MESE'
                                    df = pd.concat([df, pd.DataFrame([item])], ignore_index=True)
                                else:
                                    df = pd.concat([df, pd.DataFrame([item])], ignore_index=True)
    if 'xlsx' in ds_format:
        df.to_excel(output, index=None)
    elif 'csv' in ds_format:
        df.to_csv(output, index=None, sep=',')
    elif 'tsv' in ds_format:
        df.to_csv(output, index=None, sep='\t')
    else:
        print('[{}] is not supported.'.format(ds_format))
        raise InvalidApproach('Invalid input for datasheet!')

    if make_json:
        json_fname = '{}.json'.format(ds_fname)
        print('Creating JSON syntax template for parsing the BIDS required metadata '
                '(BIDS v{}): {}'.format(_supporting_bids_ver, json_fname))
        with open(json_fname, 'w') as f:
            import json
            from ..external.brkraw.lib.reference import COMMON_META_REF, FMRI_META_REF, FIELDMAP_META_REF
            ref_dict = dict(common=COMMON_META_REF,
                            func=FMRI_META_REF,
                            fmap=FIELDMAP_META_REF)
            json.dump(ref_dict, f, indent=4)

    print('[Important notice] The function helps to minimize the BIDS organization but does not guarantee that '
            'the dataset always meets the BIDS requirements. '
            'Therefore, after converting your data, we recommend validating '
            'your dataset using an official BIDS validator.')

def bids_convert(input, datasheet, json, output, subjecttype = None, position = None, ignore_slope = True, ignore_offset = True, ignore_rescale = True, bvec_frame = None):
    """
    Convert a Bruker raw dataset to BIDS format using a datasheet and a JSON syntax template.
    Adapted from brkraw/scripts/mrkraw.py

    Parameters
    ----------
    input : str
        The path to the input Bruker raw dataset.
    datasheet : str
        The path to the input BIDS datasheet.
    json : str
        The path to the JSON syntax template for parsing the BIDS required metadata.
    output : str
        The path to the output BIDS dataset.
    subjecttype : str
        The type of the subject. Override subject type in case the original setting was not properly set.
        Available options are (Biped, Quadruped, Phantom, Other, OtherAnimal). Default is None.
    position : str
        The position of the subject. Override position in case the original setting was not properly set.
        The position variable can be defiend as <BodyPart>_<Side>
        Available BodyParts are (Head, Foot, Tail) and sides are (Supine, Prone, Left, Right). (e.g. Head_Supine).
        Default is None.
    ignore_slope : bool
        If True, remove slope value from header. Default is True.
    ignore_offset : bool
        If True, remove offset value from header. Default is True.
    ignore_rescale : bool
        If True, remove rescale slope and intercept from header. Default is True.
    bvec_frame : str
        The reference frame of the bvecs. It can be 'subject' or None.
        If None, the bvecs correspond to the acquisition frame (read, phase, slice).
        If 'subject', the bvecs are transformed to the subject frame using the gradient orientation information
        stored in the Bruker header.
        Default is None. For more info: https://dicomifier.readthedocs.io/en/latest/diffusion/bruker/index.html
    """
    
    pd.options.mode.chained_assignment = None
    path = input
    datasheet = datasheet
    output = output
    datasheet_ext = os.path.splitext(datasheet)[-1]

    # [220202] make compatible with csv, tsv and xlsx
    if 'xlsx' in datasheet_ext:
        df = pd.read_excel(datasheet, dtype={'SubjID': str, 'SessID': str, 'run': str})
    elif 'csv' in datasheet_ext:
        df = pd.read_csv(datasheet, dtype={'SubjID': str, 'SessID': str, 'run': str}, index_col=None, header=0, sep=',')
    elif 'tsv' in datasheet_ext:
        df = pd.read_csv(datasheet, dtype={'SubjID': str, 'SessID': str, 'run': str}, index_col=None, header=0, sep='\t')
    else:
        print(f'{datasheet_ext} if not supported format.')
        raise InvalidApproach('Invalid input for datasheet!')
        
    json_fname = json
    slope, offset = set_rescale(ignore_rescale, ignore_slope, ignore_offset)

    # check if the project is session included
    if all(pd.isnull(df['SessID'])):
        # SessID was removed (not column, but value), this need to go to documentation
        include_session = False
    else:
        # if SessionID appears in datasheet, then by default session appears.
        include_session = True

    if not output:
        root_path = os.path.abspath(os.path.join(os.path.curdir, 'Data'))
    else:
        root_path = output

    mkdir(root_path)

    # prepare the required file for converted BIDS dataset
    generateModalityAgnosticFiles(root_path, json_fname)

    print('Inspect input BIDS datasheet...')

    # if the path directly contains scan files for one participant
    if 'subject' in os.listdir(path):
        dNames = ['']
    else:         # old way, when you run against the parent folder (which contains one or more scan folder).
        dNames = sorted(os.listdir(path))

    for dname in dNames:
        dpath = os.path.join(path, dname)
        try:
            dset = BrukerLoader(dpath)
            dset = override_header(dset, subjecttype, position)
            if dset.is_pvdataset:
                pvobj = dset.pvobj
                rawdata = pvobj.path
                filtered_dset = df[df['RawData'].isin([rawdata])].reset_index()

                # add Filename and Dir colomn
                filtered_dset.loc[:, 'FileName'] = [np.nan] * len(filtered_dset)
                filtered_dset.loc[:, 'Dir'] = [np.nan] * len(filtered_dset)

                # Sort filtered_dset by desc - If there are some scans with a desc and the others without desc,
                # it avoid cases where the one without desc is the first one in the list. - Cause conversion
                filtered_dset = filtered_dset.sort_values(by=['desc'], ascending=True)

                if len(filtered_dset):
                    subj_id = list(set(filtered_dset['SubjID']))[0]
                    subj_code = 'sub-{}'.format(subj_id)

                    # check if the participant is already in participants.tsv
                    with open(os.path.join(root_path, 'participants.tsv'), 'r') as f:
                        if subj_code in f.read():
                            print('Warning: Participant {} already in participants.tsv'.format(subj_code))
                        
                    # append to participants.tsv one record
                    with open(os.path.join(root_path, 'participants.tsv'), 'a+') as f:
                        f.write(subj_code + '\n')

                    filtered_dset = completeFieldsCreateFolders(df, filtered_dset, dset, include_session, root_path, subj_code)

                    list_tested_fn = []
                    # Converting data according to the updated sheet
                    print('Converting {}...'.format(dname))

                    for i, row in filtered_dset.iterrows():
                        # if ses-nan is in row.FileName, then remove "ses-nan"
                        if 'ses-nan' in row.FileName:
                            row.FileName = row.FileName.replace('_ses-nan', '')
                        if not pd.isnull(row.desc):
                            temp_fname = '{}_desc-{}_{}'.format(row.FileName, row.desc, row.modality)
                        else:
                            temp_fname = '{}_{}'.format(row.FileName, row.modality)

                        if temp_fname not in list_tested_fn:
                            # filter the DataFrame that has same filename (updated without run)
                            fn_filter = filtered_dset.loc[:, 'FileName'].isin([row.FileName])
                            fn_df = filtered_dset[fn_filter].reset_index(drop=True)

                            # filter specific modality from above DataFrame
                            md_filter = fn_df.loc[:, 'modality'].isin([row.modality])
                            md_df = fn_df[md_filter].reset_index(drop=True)

                            # filter desc from above DataFrame
                            if not pd.isnull(row.desc):
                                desc_filter = md_df.loc[:, 'desc'].isin([row.desc])
                                md_desc = md_df[desc_filter].reset_index(drop=True)
                            else:
                                md_desc = md_df
                            
                            if len(md_desc) > 1:
                                conflict_tested = []
                                for j, sub_row in md_desc.iterrows():
                                    if pd.isnull(sub_row.run):
                                        fname = '{}_run-{}'.format(sub_row.FileName, str(j+1).zfill(2))
                                    else:
                                        _ = bids_validation(df, i, 'run', sub_row.run, 3, dtype=int)
                                        fname = '{}_run-{}'.format(sub_row.FileName, str(sub_row.run).zfill(2)) # [20210822] format error
                                    
                                    fname_copy = fname
                                    if sub_row.desc: # not pd.isnull(sub_row.desc) and sub_row.desc != '':
                                        fname_copy = '{}_desc-{}'.format(fname_copy, sub_row.desc)

                                    if fname_copy in conflict_tested:
                                        raise ValueConflictInField('ScanID:[{}] Conflict error. '
                                                                    'The [run] index value must be unique '
                                                                    'among the scans with the same modality.'
                                                                    ''.format(sub_row.ScanID))
                                    else:
                                        conflict_tested.append(fname_copy)
                                    build_bids_json(dset, sub_row, fname, json_fname, slope=slope, offset=offset)
                            else:
                                fname = '{}'.format(row.FileName)
                                build_bids_json(dset, row, fname, json_fname, slope=slope, offset=offset, bvec_frame=bvec_frame)
                            list_tested_fn.append(temp_fname)
                        
                        # Remove current row from the DataFrame if desc is not null. (Case when one row has a desc and the other not)
                        if not pd.isnull(row.desc):
                            filtered_dset = filtered_dset.drop(i)

                    print('...Done.')
        except FileNotValidError:
            pass