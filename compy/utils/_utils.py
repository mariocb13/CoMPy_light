import os
import pathlib

class DEFAULT(object):
    """ Default values of the CoMPy toolbox """
    
    # Folder tree
    base_dir     = pathlib.Path(__file__).parent.parent.parent.resolve()._str
    compy_dir    = os.path.join(base_dir, "compy")
    meta_dir     = os.path.join(base_dir, "meta")

    # External libraries
    matlab_dir    = os.path.join(compy_dir, "matlab")
    remmi_dir     = os.path.join(matlab_dir, r"+remmi")
    rats_executable = os.path.join(compy_dir, "external", "RATS")
    ihMT_proc_dir = os.path.join(compy_dir, "external", "ihMT-proc")
    perens_atlas  = os.path.join(compy_dir, "external", "PerensAtlas")
    
    # This is no longer used and will be removed in the future (deprecated in favor of brkRaw)
    # io._image.dcm2bids 
    clobber       = False      # Overwrite file if already in BIDS folder
    forceDcm2niix = False      # Forces a cleaning of a previous execution of dcm2niix
    log_level     = "CRITICAL" # Logging level

    # REMMI labels
    remmiLabels= ['RO','PE1','PE2','NE','NC','NS','DW','IR','MT','BS','NR'] 
    # RO = Readout direction, PE* = Phase encoding direction, NE = Echo
    # NC = Coil, NS = Slice, DW = Diffusion, IR = Inversion/MTIR images,
    # MT = Magnetization transfer offset, BS = B0 shift, NR = Number of repetitions

    # Entity table - BIDS specification
    # https://bids-specification.readthedocs.io/en/v1.7.0/99-appendices/04-entity-table.html
    entityTableKeys = ["sub", "ses", "task", "acq", "ce", "rec",
                       "dir", "run", "mod", "echo", "flip", "inv",
                       "mt", "part", "recording", "desc"]

    # Correspondency between REMMI labels and BIDS entities
    remmiLabels2bids = {"IR": "inv", "MT": "mt", "NR": "run", "NE": "echo"} # We could PE = dir
    bids2remmiLabels = {"inv": "IR", "mt": "MT", "run": "NR", "echo": "NE"} # We could PE = dir

    # SAM model checkpoints (b = base, l = large, h = huge)
    sam_checkpoints = os.path.join(base_dir, "checkpoints", "SAM")
    sam_checkpoint_vit_b = os.path.join(sam_checkpoints, "sam_vit_b_01ec64.pth")
    sam_checkpoint_vit_l = os.path.join(sam_checkpoints, "sam_vit_l_0b3195.pth")
    sam_checkpoint_vit_h = os.path.join(sam_checkpoints, "sam_vit_h_4b8939.pth")


    

def get_matlab_path():
    ''' Returns the path of the matlab engine '''
    import matlab.engine
    return matlab.engine.find_matlab()

# TODO: Make some code for having checkpoints!
def save_checkpoint():
    pass

def load_checkpoint():
    pass
 