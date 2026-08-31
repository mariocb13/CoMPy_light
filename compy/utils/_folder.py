import os
import shutil
from datetime import datetime
from time import sleep

import numpy as np

def remove_contents(folder_path):
    '''
    Removes all the contents of a folder
    '''
    for root, dirs, files in os.walk(folder_path):
        for f in files:
            os.unlink(os.path.join(root, f))
        for d in dirs:
            shutil.rmtree(os.path.join(root, d), ignore_errors=True)
            
def create_folder_with_timestamp(folder_path):
    '''
    Creates a folder with a timestamp.
    '''
    now = datetime.now()
    time = now.strftime("%m%d%Y_%H%M%S")
    aux_dir = os.path.join(folder_path, 'aux_dir' + time)
    if not os.path.exists(aux_dir):
        os.makedirs(aux_dir)
    else: # Race condition
        sleep(np.random.randint(3))
        now = datetime.now()
        time = now.strftime("%m%d%Y_%H%M%S")
        aux_dir = os.path.join(folder_path, 'aux_dir' + time)
        os.makedirs(aux_dir)
        
    return aux_dir