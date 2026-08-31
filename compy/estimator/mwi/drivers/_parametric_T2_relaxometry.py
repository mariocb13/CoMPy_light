import numpy as np
from   joblib import Parallel, delayed
import multiprocessing
import nibabel as nib

import warnings
import progressbar

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import ndimage
import torch

matplotlib.rcParams['text.usetex']=True
#matplotlib.rcParams['text.latex.unicode']=True

import sys
sys.path.append("..")

from scipy.optimize import LinearConstraint
import scipy.ndimage.filters as filt

from ....simulator import epg_signal
from ....optimizers import minimizer
from .._fa_estimation import fitting_slice_FA_spline_method, fitting_slice_FA_brute_force

warnings.filterwarnings("ignore",category=FutureWarning)
epsilon=1.0e-16

n_compartments = 3 # Do not change. Changing it requires major changes in the code.
fixed_T2_myelin = 15
fixed_T2_IE     = 80
fixed_T2_FW     = 2000

# Default bounds and constrains
# M0, MWF, T2_MWF, IEWF, T2_IE, FWF, T2_FWF
# x0_global     = [None, 0.1, 40, 0.89, 60, 0.01, 2000] # initial estimate
A_global  = np.array([[0, 1, 0, 1, 0, 1, 0]]) # Equality constrains 1 <= A @ x <= 1

#===============================================================================
#                                FUNCTIONS
#===============================================================================

def signal_model(params, n_echoes, n_compartments, tau, T1, TR, flip_angle, steady_state):
    """
    Signal model for N compartments MSE relaxometry parametric model - EPG simulation

    Parameters
    ----------
    params : array_like
        Parameters to be optimized
        params[0] = M0
        params[n*2+1] = s          (signal fraction)
        params[n*2+2] = T2         (T2 relaxation time)
    n_echoes : int
        Number of echoes
    n_compartments : int
        Number of compartments
    tau : float
        Echo spacing
    T1 : float
        T1 relaxation time. It is assumed that all compartments have the same T1.
    TR : float
        Repetition time
    flip_angle : float
        Flip angle in degrees
    steady_state : bool
        If True, steady state signal is assumed.

    Returns
    -------
    signal : array_like
        Signal model
    """

    # EPG signal
    signal = np.zeros((n_echoes, 1))
    for i in range(n_compartments):
        s = params[2 * i + 1]
        T2 = params[2*i + 2]
        signal += s * epg_signal( n_echoes, tau, np.array([1.0/T1]), np.array([1.0/T2]), np.radians(flip_angle), np.radians(flip_angle/2.0) )
    signal = params[0] * signal # M0 * signal

    if steady_state:
        signal = signal * (1 - np.exp(-TR/T1))
    signal = np.squeeze(signal)
    return signal

def signal_model_precomputed(params, n_echoes, n_compartments, tau, T1, TR, flip_angle, steady_state, Dict_3d):
    """
    Signal model for N compartments MSE relaxometry parametric model - EPG simulation
    It uses a precomputed dictionary for speeding up the computation.

    Parameters
    ----------
    params : array_like
        Parameters to be optimized
        params[0] = M0
        params[n*2+1] = s          (signal fraction)
        params[n*2+2] = T2         (T2 relaxation time)
    n_echoes : int
        Number of echoes
    n_compartments : int
        Number of compartments
    tau : float
        Echo spacing
    T1 : float
        T1 relaxation time. It is assumed that all compartments have the same T1.
    TR : float
        Repetition time
    flip_angle : float
        Flip angle in degrees
    steady_state : bool
        If True, steady state signal is assumed.
    Dict_3d : Dict
        Precomputed dictionary 
        Dict_3d['alphas'] = alpha_values
        Dict_3d['T2s']    = T2_values
        Dict_3d['data']   = data (nEchoes, T2s, len(alpha_values))

    Returns
    -------
    signal : array_like
        Signal model
    """
    alphas = Dict_3d['alphas']
    T2s   = Dict_3d['T2s']
    data  = Dict_3d['data']

    signal = np.zeros((n_echoes))
    for i in range(n_compartments):
        s = params[2 * i + 1]
        T2 = params[2*i + 2]
        
        # scat = ndimage.map_coordinates(scatter, coords, order=1)
        coords_n_echoes = np.arange(n_echoes)
        T2_aux       = np.ones(n_echoes) * T2
        alpha_aux    = np.ones(n_echoes) * flip_angle

        coords_T2    = len(T2s)*(T2_aux-T2s[0])/(T2s[-1]-T2s[0])
        if len(alphas) == 1:
            coords_alpha = np.zeros(n_echoes)
        else:
            coords_alpha = len(alphas)*(alpha_aux-alphas[0])/(alphas[-1]-alphas[0])

        coords       = [coords_n_echoes, coords_T2, coords_alpha]
        decay        = ndimage.map_coordinates(data, coords, order=1, mode='reflect') # Mode makes no sense if FA is lower than 90 degrees
        signal       += s * decay

    signal = params[0] * signal # M0 * signal

    if steady_state:
        signal = signal * (1 - np.exp(-TR/T1))
    signal = np.squeeze(signal)
    return signal

def obj_fun(params, data, tau, T1, TR, steady_state, fixed_T2s, flip_angle, Dict_3d):
    """
    Objective function for fitting N compartments MSE relaxometry parametric model

    Parameters
    ----------
    params : array_like
        Parameters to be optimized
        params[0] = M0
        params[n*2+1] = s          (signal fraction)
        params[n*2+2] = T2         (T2 relaxation time)
    data : array_like
        Measured data to be fitted
    tau : float
        Echo spacing
    T1 : float
        T1 relaxation time. It is assumed that all compartments have the same T1.
    TR : float
        Repetition time
    steady_state : bool
        If True, steady state signal is used for fitting
    flip_angle : float
        Flip angle in degrees
        
    Returns
    -------
    cost_fun : float
        Cost function value
    """

    n_echoes = data.shape[-1]
    params = _get_input_signal_model(params, fixed_T2s)
    # EPG signal
    if Dict_3d is None:
        signal = signal_model(params, n_echoes, n_compartments, tau, T1, TR, flip_angle, steady_state)
    else:
        signal = signal_model_precomputed(params, n_echoes, n_compartments, tau, T1, TR, flip_angle, steady_state, Dict_3d)

    # Cost function (Mean squared error)
    term     = data - signal

    # Weights inverse to the echo time
    w = 1/(np.arange(1,n_echoes+1))
    w = (w/np.sum(w))*n_echoes
    
    term = w*term
    
    cost_fun = np.squeeze(term.T @ term)
    return cost_fun

def fitting_voxel(data, x0, bnds, constrains, method, tau, T1, TR, steady_state, fixed_T2s, flip_angle, Dict_3d = None):
    res     = minimizer(obj_fun, method=method, x0 = x0, bounds = bnds, constraints = constrains, args=(data, tau, T1, TR, steady_state, fixed_T2s, flip_angle, Dict_3d), polish = True)
    reg_sol = res.x
    reg_sol = _get_input_signal_model(reg_sol, fixed_T2s)
    return reg_sol, res.fun

def _get_input_signal_model(params, fixed_T2s):
    if type(params) is list():
        params = np.array(params)
        
    if fixed_T2s[0]:
        params = np.concatenate((params[0:2], [fixed_T2_myelin], params[2:]))
    if fixed_T2s[1]:
        params = np.concatenate((params[0:4], [fixed_T2_IE], params[4:]))
    if fixed_T2s[2]:
        params = np.concatenate((params[0:6], [fixed_T2_FW], params[6:]))
    
    return params

def fitting_slice_general(mask_1d, data_1d, FA_1d, nx, x0, bounds, constrains, method, tau, T1, TR, steady_state = False, fixed_T2s = [False, False, False], Dict_3d = None):
    """ Fit MSE relaxometry parametric model of N comparments to a slice of data """

    # --------------------------------------
    nEchoes           = data_1d.shape[1]
    tmp_signal        = np.zeros((nx, nEchoes))
    tmp_K             = np.zeros((nx)) # M0    
    tmp_compartments  = np.zeros((nx, n_compartments*2)) # s, T2

    totVoxels_sclices = np.count_nonzero(mask_1d)

    if totVoxels_sclices > 0 :
        # ----------------------------------------------------------------------
        #                       Voxelwise estimation
        # ----------------------------------------------------------------------
        for voxelx in range(0, nx):
            if (mask_1d[voxelx] > 0.0) & (np.sum(data_1d[voxelx, :]) > 0.0):
                # ==================== Reconstruction
                data_xyz   = np.ascontiguousarray(data_1d[voxelx, :])
                fa_i       = np.int64(FA_1d[voxelx])
                km_i       = data_xyz[0]

                if km_i > 0:  # only if there is signal
                    # Update the x0 and bound
                    x0[0]        = data_xyz[0] # M0
                    bnds_list    = list(bounds)
                    bnds_list[0] = (0, data_xyz[0]*4) # The upper bound for M0 is set to 4 times the first echo (bnds_list[0][1])
                    bounds       = tuple(bnds_list)

                    # Fit
                    sol, cost_fun = fitting_voxel(data_xyz, x0, bounds, constrains, method, tau, T1, TR, steady_state, fixed_T2s, fa_i, Dict_3d)
                    if Dict_3d is None:
                        predicted_data_xyz = signal_model(sol, nEchoes, n_compartments, tau, T1, TR, fa_i, steady_state)
                    else:
                        predicted_data_xyz = signal_model_precomputed(sol, nEchoes, n_compartments, tau, T1, TR, fa_i, steady_state, Dict_3d)
                    
                    # ---------------------------
                    tmp_K[voxelx]        = sol[0]
                    tmp_compartments[voxelx, :] = sol[1:]
                    tmp_signal[voxelx,:] = predicted_data_xyz

    return tmp_K, tmp_compartments, tmp_signal

def fitting_slice(mask_1d, data_1d, FA_1d, nx, tau, T1, TR, x0, bounds, method, steady_state = False, fixed_T2s = [False, False, False], Dict_3d = None):
    x0, bounds, constrains = _get_bounds_and_constrains(x0, fixed_T2s, bounds)
    
    tmp_K, tmp_compartments, tmp_signal = fitting_slice_general(mask_1d, data_1d, FA_1d, nx, x0, bounds, constrains, method, tau, T1, TR, steady_state, fixed_T2s, Dict_3d)
    
    tmp_MWF      = tmp_compartments[:, 0]
    tmp_T2_MWF   = tmp_compartments[:, 1]
    tmp_IEWF     = tmp_compartments[:, 2]
    tmp_T2_IE    = tmp_compartments[:, 3]
    tmp_FWF      = tmp_compartments[:, 4]
    tmp_T2_FWF   = tmp_compartments[:, 5]
    return tmp_K, tmp_MWF, tmp_T2_MWF, tmp_IEWF, tmp_T2_IE, tmp_FWF, tmp_T2_FWF, tmp_signal

def _get_bounds_and_constrains(x0_global, fixed_T2s, bounds_global):
    
    # Most generic case
    x0     = x0_global.copy()     # initial estimate
    bounds = bounds_global.copy() # bounds
    A      = A_global.copy()      # Equality constrains 1 <= A @ x <= 1
    
    del_idx = []
    if fixed_T2s[0]:
        del_idx.append(2)
    if fixed_T2s[1]:
        del_idx.append(4)
    if fixed_T2s[2]:
        del_idx.append(6)
    
    x0     = np.delete(x0, del_idx)
    bounds = np.delete(bounds, del_idx, axis = 0)
    bounds = [tuple(i) for i in bounds]
    A      = np.delete(A, del_idx)
    constrains = LinearConstraint(A, 1, 1)
    
    return x0, bounds, constrains
    
#_______________________________________________________________________________

def parametric_mwf(TE_array, path_to_data, path_to_mask, path_to_save_data, TR, FA_method, FA_smooth,
                   x0 = [None, 0.1, 20, 0.89, 60, 0.01, 500],
                   bounds = [(0, None), (0, 1), (10, 40), (0, 1), (41, 200), (0, 1), (201, 500)],
                   method = 'trust-constr',
                   steady_state = False, fixed_T2s = [False, False, False], fixed_T1 = 1000,
                   num_cores = 1, use_gpu = True, save_results = True):
    '''
    This function estimates the MWF using the parametric method.
    
    Parameters
    ----------
    TE_array : array_like
        Array with the echo times (ms)
    path_to_data : str
        Path to the data
    path_to_mask : str
        Path to the mask
    path_to_save_data : str
        Path to save the results
    TR : float
        Repetition time (ms)
    FA_method : str
        Method to estimate the flip angle map. Options: 'fixed', 'spline', 'none'
    FA_smooth : bool
        Smoothing factor for the flip angle map
    x0 : list of float, optional
        Initial guess for the parameters of the model. The list must have 7
        values with the following order: [M0, MWF, T2_M, IEWF, T2_IE, FWF, T2_FWF].
        The default is [None, 0.1, 20, 0.89, 60, 0.01, 500].
    bounds : list of tuples, optional
        Bounds for the parameters of the model. The list must have 7 tuples
        with the following order: [M0, MWF, T2_M, IEWF, T2_IE, FWF, T2_FWF]. 
        The default is [(0, None), (0, 1), (10, 40), (0, 1), (41, 200), (0, 1), (201, 500)].
    method : str, optional
        Optimization method. The default is 'trust-constr'.
        Options: scipy.optimize.minimize methods and 'differential_evolution'.
    steady_state : bool, optional
        If True, the steady state signal is used. The default is False.
    fixed_T2s : list of bool, optional
        If True, the T2 of the MWF, IEWF and FWF are fixed to 20, 64 and 1000 ms, respectively. The default is [False, False, False].
    num_cores : int, optional
        Number of cores to use. The default is 1.
    save_results : bool, optional
        If True, the results are saved. The default is True.
    '''
    
    cuda_available = torch.cuda.is_available()
    if cuda_available and use_gpu:
        from ....simulator import create_Dic_3D_gpu as create_Dic_3D
    else:
        from ....simulator import create_Dic_3D

    # Load Data and Mask
    img      = nib.load(path_to_data)
    data     = img.get_fdata()
    data     = data.astype(np.float64, copy=False)

    img_mask = nib.load(path_to_mask)
    mask     = img_mask.get_fdata()
    mask     = mask.astype(np.int64, copy=False)
    if len(mask.shape) == 4:
        mask = mask[:,:,:,0]

    tau = TE_array[1] - TE_array[0]
    print('--------- Data shape -----------------')
    if len(data.shape) == 3: # 2D acquisition + multiple echoes
        data = np.expand_dims(data, axis=2)
    if len(mask.shape) == 2:
        mask = np.expand_dims(mask, axis=-1)
        
    nx, ny, nz, nt = data.shape
    print(data.shape)
    print('--------------------------------------')

    for c in range(nt):
        data[:,:,:,c] = data[:,:,:,c] * mask

    # Initialize the output
    K_global  = np.zeros((nx, ny, nz))
    MWF       = np.zeros((nx, ny, nz))
    T2_M      = np.zeros((nx, ny, nz))
    IEWF      = np.zeros((nx, ny, nz))
    T2_IE     = np.zeros((nx, ny, nz))
    FWF       = np.zeros((nx, ny, nz))
    T2_FWF    = np.zeros((nx, ny, nz))
    Predicted_Data4D = np.zeros((nx, ny, nz, nt))
    FA        = np.zeros((nx, ny, nz))
    FA_index  = np.zeros((nx, ny, nz))
    Residuals = np.zeros((nx, ny, nz, nt))

    # -------------------------------------------------------------------------#
    # ----------------------- Flip angle estimation ---------------------------#
    # -------------------------------------------------------------------------#
    print('Step #1: Estimation of flip angles (non-parametric approach):')
    Npc     = 96
    T2m0   = bounds[2][0]
    T2csf  = bounds[6][1]

    T2s     = np.logspace(np.log10(T2m0), np.log10(T2csf), num=Npc, endpoint=True, base=10.0)
    T1s     = fixed_T1*np.ones_like(T2s)
    nEchoes = nt

    if FA_method == 'spline':
        N_alphas     = 91*3 # (steps = 0.333 degrees, from 90 to 180)
        alpha_values = np.linspace(90.0,  180.0,  N_alphas)
        Dic_3D       = create_Dic_3D(Npc, T2s, T1s, nEchoes, tau, alpha_values, TR)
        #alpha_values_spline = np.round( np.linspace(90.0, 180.0, 8) )
        alpha_values_spline = np.linspace(90.0, 180.0, 15)
        Dic_3D_LR    = create_Dic_3D(Npc, T2s, T1s, nEchoes, tau, alpha_values_spline, TR)

    if FA_method == 'brute-force':
        N_alphas     = 91 # (steps = 1.0 degrees, from 90 to 180)
        alpha_values = np.linspace(90.0,  180.0,  N_alphas)
        Dic_3D       = create_Dic_3D(Npc, T2s, T1s, nEchoes, tau, alpha_values, TR)

    if FA_method == 'fixed':
        N_alphas = 1
        alpha_values = np.array([180])
        Dic_3D       = create_Dic_3D(Npc, T2s, T1s, nEchoes, tau, alpha_values, TR)

    if steady_state: # Only if T1 is assumed constant!!
        Dic_3D = (1.0 - np.exp(-TR/T1s[0])) * Dic_3D

    if FA_smooth == 'yes':
        # Smoothing the data for a robust B1 map estimation
        data_smooth = np.zeros((nx,ny,nz,nt))
        sig_g = 2.0
        for c in range(nt):
            data_smooth[:,:,:,c] = filt.gaussian_filter(np.squeeze(data[:,:,:,c]), sig_g, 0)
    else:
        data_smooth = data.copy()

    for voxelz in progressbar.progressbar(range(nz), redirect_stdout=True):
        #print('Estimation of flip angles: slice', voxelz+1)
        print(voxelz+1, ' slices processed')
        # Parallelization by rows: this is more efficient for computing a single or a few slices
        mask_slice = mask[:,:,voxelz]
        data_slice = data_smooth[:,:,voxelz,:]
        #FA_par = Parallel(n_jobs=num_cores)(delayed(fitting_slice_FA)(mask_slice[:, voxely], data_slice[:,voxely,:], nx, Dic_3D, alpha_values) for voxely in tqdm(range(ny)))
        if FA_method == 'brute-force':
            FA_par = Parallel(n_jobs=num_cores, backend='multiprocessing')(delayed(fitting_slice_FA_brute_force)(mask_slice[:, voxely], data_slice[:,voxely,:], nx, Dic_3D, alpha_values) for voxely in range(ny))
            for voxely in range(ny):
                FA[:,voxely,voxelz]       = FA_par[voxely][0]
                FA_index[:,voxely,voxelz] = FA_par[voxely][1]
        elif FA_method == 'spline':
            FA_par = Parallel(n_jobs=num_cores, backend='multiprocessing')(delayed(fitting_slice_FA_spline_method)(Dic_3D_LR, Dic_3D, data_slice[:,voxely,:], mask_slice[:, voxely], alpha_values_spline, nx, alpha_values) for voxely in range(ny))
            for voxely in range(ny):
                FA[:,voxely,voxelz]       = FA_par[voxely][0]
                FA_index[:,voxely,voxelz] = FA_par[voxely][1]
        elif FA_method == 'fixed':
            FA = np.ones((nx, ny, nz))*180
            FA_index = np.ones((nx, ny, nz))
            FA_par = Parallel(n_jobs=num_cores, backend='multiprocessing')(delayed(fitting_slice_FA_brute_force)(mask_slice[:, voxely], data_slice[:,voxely,:], nx, Dic_3D, alpha_values) for voxely in range(ny))
            for voxely in range(ny):
                FA[:,voxely,voxelz]       = FA_par[voxely][0]
                FA_index[:,voxely,voxelz] = FA_par[voxely][1]
    del data_smooth

    # -------------------------------------------------------------------------#
    # -------------------------- Estimation -----------------------------------#
    # -------------------------------------------------------------------------#
    print ('Step #2: Voxelwise Estimation (Parametric approach):')

    number_of_cores = multiprocessing.cpu_count()
    if num_cores == -1:
        num_cores = number_of_cores
        print ('Using all CPUs: ', number_of_cores)
    else:
        print ('Using ', num_cores, ' CPUs from ', number_of_cores)
    #end if

    # Assume fixed T1 for all compartments
    # TODO: Give different T1 for each compartment (ie., change T1 for the different T2 ranges)
    T1      = fixed_T1 # ms
    Npc     = np.int64(T2csf - T2m0) # Number of compartments
    T2s     = np.linspace(T2m0, T2csf, num=Npc) # Interpolation only for regular grids
    # np.logspace(np.log10(5), np.log10(2000), num=Npc, endpoint=True, base=10.0)
    T1s     = T1*np.ones_like(T2s)
    
    Dic_3D_data  = create_Dic_3D(Npc, T2s, T1s, nEchoes, tau, alpha_values, TR)
    Dic_3D = {
        'alphas': alpha_values,
        'T2s': T2s,
        'data': Dic_3D_data
    }

    for voxelz in progressbar.progressbar(range(nz), redirect_stdout=True):
        print(voxelz+1, ' slices processed')
        # Parallelization by rows: this is more efficient for computing a single or a few slices
        mask_slice = mask[:,:,voxelz]
        data_slice = data[:,:,voxelz,:]
        FA_slice   = FA[:,:,voxelz]
        Estimated_parameters = Parallel(n_jobs=num_cores, backend='multiprocessing')(
            delayed(fitting_slice)(
                mask_slice[:, voxely], data_slice[:,voxely,:], FA_slice[:,voxely], nx, tau, T1, TR, x0, bounds, method, steady_state, fixed_T2s, Dic_3D) for voxely in range(ny))
        for voxely in range(ny):
            K_global[:,voxely,voxelz] = Estimated_parameters[voxely][0]
            MWF[:,voxely,voxelz]      = Estimated_parameters[voxely][1]
            T2_M[:,voxely,voxelz]     = Estimated_parameters[voxely][2]
            IEWF[:,voxely,voxelz]     = Estimated_parameters[voxely][3]
            T2_IE[:,voxely,voxelz]    = Estimated_parameters[voxely][4]
            FWF[:,voxely,voxelz]      = Estimated_parameters[voxely][5]
            T2_FWF[:,voxely,voxelz]   = Estimated_parameters[voxely][6]
            Predicted_Data4D[:,voxely,voxelz,:] = Estimated_parameters[voxely][7]
            Residuals[:,voxely,voxelz,:] = Estimated_parameters[voxely][7] - data_slice[:,voxely,:]
            
    Residuals = data - Predicted_Data4D
    for voxelt in range(nEchoes):
        Residuals[..., voxelt] = Residuals[..., voxelt]*mask

    
    # -------------------------------------------------------------------------#
    # -------------------------- Save results ---------------------------------#
    # -------------------------------------------------------------------------#
    if save_results:
        print('Step #3: Save to disk:')
        outImg = nib.Nifti1Image(K_global, img.affine, img.header)
        print('Saving M0 map to :', path_to_save_data + 'M0.nii.gz')
        nib.save(outImg, path_to_save_data + 'M0.nii.gz')

        outImg = nib.Nifti1Image(MWF, img.affine, img.header)
        print('Saving myelin water fraction map to :', path_to_save_data + 'MWF.nii.gz')
        nib.save(outImg, path_to_save_data + 'MWF.nii.gz')

        outImg = nib.Nifti1Image(T2_M, img.affine, img.header)
        print('Saving T2 myelin water fraction map to :', path_to_save_data + 'T2_M.nii.gz')
        nib.save(outImg, path_to_save_data + 'T2_M.nii.gz')

        outImg = nib.Nifti1Image(IEWF, img.affine, img.header)
        print('Saving intra-extra water fraction map to :', path_to_save_data + 'IEWF.nii.gz')
        nib.save(outImg, path_to_save_data + 'IEWF.nii.gz')

        outImg = nib.Nifti1Image(T2_IE, img.affine, img.header)
        print('Saving T2 intra-extra water fraction map to :', path_to_save_data + 'T2_IE.nii.gz')
        nib.save(outImg, path_to_save_data + 'T2_IE.nii.gz')

        outImg = nib.Nifti1Image(T2_FWF, img.affine, img.header)
        print('Saving T2 free water fraction map to :', path_to_save_data + 'T2_FWF.nii.gz')
        nib.save(outImg, path_to_save_data + 'T2_FWF.nii.gz')

        outImg = nib.Nifti1Image(FWF, img.affine, img.header)
        print('Saving quasi free water fraction map to :', path_to_save_data + 'FWF.nii.gz')
        nib.save(outImg, path_to_save_data + 'FWF.nii.gz')

        outImg = nib.Nifti1Image(Predicted_Data4D, img.affine, img.header)
        print('Saving predicted signal to :', path_to_save_data + 'Est_Signal.nii.gz')
        nib.save(outImg, path_to_save_data + 'Est_Signal.nii.gz')

        outImg = nib.Nifti1Image(FA, img.affine, img.header)
        print('Saving estimated flip angle to :', path_to_save_data + 'FA.nii.gz')
        nib.save(outImg, path_to_save_data + 'FA.nii.gz')

        outImg = nib.Nifti1Image(FA, img.affine, img.header)
        print('Saving the residuals :', path_to_save_data + 'Residuals.nii.gz')
        nib.save(outImg, path_to_save_data + 'Residuals.nii.gz')
        
    print ('Done!')
    return K_global, MWF, T2_M, IEWF, T2_IE, FWF, T2_FWF, Predicted_Data4D, FA
