from warnings import warn
import torch
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

## Driver functions for EPG simulations ##
def create_Dic_3D_gpu(Npc, T2s, T1s, nEchoes, tau, alpha_values, TR, steady_state = False):
    '''
    Parameters
    ----------
    Npc : int
        Number of compartments
    T2s : array
        Array of T2 values (in ms)
    T1s : array
        Array of T1 values (in ms)
    nEchoes : int
        Number of echoes
    tau : float
        Echo spacing (in ms)
    alpha_values : array
        Array of flip angles (in degrees)
    TR : float
        Repetition time (in ms)

    Returns
    -------
    Dic_3D : array
        3D dictionary of size (nEchoes, Npc, len(alpha_values))
    '''
    dim3   = len(alpha_values)
    Dic_3D = np.zeros((nEchoes, Npc, dim3))
    for iter in range(dim3):
        _, epg = create_met2_design_matrix_epg_gpu(T2s, T1s, nEchoes, tau, tau, alpha_values[iter], TR, steady_state)
        Dic_3D[:,:,iter] = epg.cpu().numpy().T
    #end for
    return Dic_3D

def create_met2_design_matrix_epg_gpu(T2s, T1s, nEchoes, first_te, tau, flip_angle, TR, steady_state=False):
    """ Runs EPG to generate the EPG matrix from input parameters 
    
    Parameters
    ----------
    T2s : numpy array
        Vector of T2 times (in milliseconds)
    T1s : numpy array
        Vector of T1 times (in milliseconds)
    nEchoes : int
        Number of echoes
    first_te : float
        First echo time in milliseconds
    tau : float
        Echo spacing in milliseconds
    flip_angle : float
        Flip angle in degrees
    TR : float
        Repetition time in milliseconds
    steady_state : bool
        If True, the steady state signal is simulated
        (1.0 - np.exp(-TR/T1s[cols]))

    Returns
    -------
    TE : array (n_echoes)
        Echo times.
    epg : array (n_T2s, n_echoes)
        EPG matrix.
    """

    # logger.info('Generating EPG matrix')
    ex_pulse  = torch.deg2rad(torch.tensor(flip_angle/2, dtype=torch.float32)).to(device)
    ref_pulse = torch.deg2rad(torch.tensor(flip_angle))*torch.ones(1, nEchoes)
    ref_pulse = ref_pulse.to(device)
    
    T2_array = torch.tensor(T2s, dtype=torch.float32, device=device)
    T1_array = torch.tensor(T1s, dtype=torch.float32, device=device)

    epg = SE_sim(ex_pulse, ref_pulse, first_te, tau, T1_array, T2_array, TR)[:,:,0]
    TE = torch.arange(first_te, first_te + nEchoes*tau, tau, device=device)

    if steady_state:
        ss = (1.0 - torch.exp(-TR/T1_array)).view(-1, 1) # Array of size Npc
        epg = ss * epg

    epg = epg.half()
    return TE, epg

## Auxiliary functions ##

def get_precomputed_matrices(batch_size, alphas, T):
    cosa2 = torch.cos(alphas/2.)**2
    sina2 = torch.sin(alphas/2.)**2
    cosa = torch.cos(alphas)
    sina = torch.sin(alphas)

    RR = torch.zeros(batch_size, 3, 3, T, device=alphas.device)

    RR[:, 0, 0, :] = cosa2
    RR[:, 0, 1, :] = sina2
    RR[:, 0, 2, :] = sina

    RR[:, 1, 0, :] = sina2
    RR[:, 1, 1, :] = cosa2
    RR[:, 1, 2, :] = -sina

    RR[:, 2, 0, :] = -0.5 * sina
    RR[:, 2, 1, :] = 0.5 * sina
    RR[:, 2, 2, :] = cosa
    return RR


def rf(matrices, FpFmZ):
    """ Propagate EPG states through an RF rotation of
    alpha (radians). Assumes CPMG condition, i.e.
    magnetization lies on the real x axis.
    """
    return torch.matmul(matrices, FpFmZ)


def rf_ex(FpFmZ, alpha):
    "Same as rf2_ex, but only returns FpFmZ"""
    return rf2_ex(FpFmZ, alpha)[0]


def rf2_ex(FpFmZ, alpha):
    """ Propagate EPG states through an RF excitation of
    alpha (radians) along the y direction, i.e. phase of pi/2.
    in Pytorch
    INPUT:
        FpFmZ = 3xN vector of F+, F- and Z states.
        alpha = RF pulse flip angle in radians

    OUTPUT:
        FpFmZ = Updated FpFmZ state.
        RR = RF rotation matrix (3x3).

    """

    try:
        alpha = alpha[0]
    except:
        pass

    if torch.abs(alpha) > 2 * np.pi:
        warn('rf2_ex: Flip angle should be in radians! alpha=%f' % alpha)

    cosa2 = torch.cos(alpha/2.)**2
    sina2 = torch.sin(alpha/2.)**2

    cosa = torch.cos(alpha)
    sina = torch.sin(alpha)
    RR = torch.tensor([[cosa2, -sina2, sina],
                       [-sina2, cosa2, sina],
                       [-0.5 * sina, -0.5 * sina, cosa]], device=alpha.device)
    FpFmZ = torch.matmul(RR, FpFmZ)

    return FpFmZ, RR


def relax_mat(T, T1, T2):
    E2 = torch.exp(-T/T2)
    E1 = torch.exp(-T/T1)

    # Decay of states due to relaxation alone.
    mat = torch.stack([E2, E2, E1], dim=1)
    EE = torch.diag_embed(mat)
    # TODO Switch to point-wise multiplication
    return EE


def relax(FpFmZ, T1, T2, EE, RR):
    """ Propagate EPG states through a period of relaxation over
    an interval T.
    torch
    INPUT:
        FpFmZ = 3xN vector of F+, F- and Z states.
        T1, T2 = Relaxation times (same as T)
        T = Time interval (same as T1,T2)

    OUTPUT:
        FpFmZ = updated F+, F- and Z states.
        EE = decay matrix, 3x3 = diag([E2 E2 E1]);

   """
    FpFmZ = torch.matmul(EE, FpFmZ)         # Apply Relaxation
    FpFmZ[:, 2, 0] = FpFmZ[:, 2, 0] + RR    # Recovery

    return FpFmZ


def grad(FpFmZ, i, noadd=False):
    """Propagate EPG states through a "unit" gradient. Assumes CPMG condition,
    i.e. all states are real-valued.

    INPUT:
        FpFmZ = 3xN vector of F+, F- and Z states.
        noadd = True to NOT add any higher-order states - assume
                that they just go to zero.  Be careful - this
                speeds up simulations, but may compromise accuracy!

    OUTPUT:
        Updated FpFmZ state.

    """
    x = FpFmZ.clone()            # required to avoid in-place memory op
    FpFmZ[:, 0, 1:] = x[:, 0, :-1]     # shift Fp states
    FpFmZ[:, 1, :-1] = x[:, 1, 1:]     # shift Fm states
    FpFmZ[:, 1, -1] = 0             # Zero highest Fm state
    FpFmZ[:, 0, 0] = FpFmZ[:, 1, 0]

    return FpFmZ


def FSE_TE(FpFmZ, T1, T2, i, EE, RR, matrices, noadd=True, recovery=True):
    """ Propagate EPG states through a full TE, i.e.
    relax -> grad -> rf -> grad -> relax.
    Assumes CPMG condition, i.e. all states are real-valued.

    INPUT:
        FpFmZ = 3xN vector of F+, F- and Z states.
        alpha = RF pulse flip angle in radians
        T1, T2 = Relaxation times (same as TE)
        TE = Echo Time interval (same as T1, T2)
        noadd = True to NOT add any higher-order states - assume
                that they just go to zero.  Be careful - this
                speeds up simulations, but may compromise accuracy!

    OUTPUT:
        FpFmZ = updated F+, F- and Z states.

   """
    FpFmZ = relax(FpFmZ, T1, T2, EE, RR)
    FpFmZ = grad(FpFmZ, noadd, i)
    FpFmZ = rf(matrices[:, :, :, i], FpFmZ)
    FpFmZ = grad(FpFmZ, noadd, i)
    FpFmZ = relax(FpFmZ, T1, T2, EE, RR)

    return FpFmZ


# Full FSE EPG function across T time points

def FSE_signal2_ex(angle_ex_rad, angles_rad, first_te, tau, T1, T2, B1=1.):
    """Simulate Fast Spin-Echo CPMG sequence with specific flip angle train.
    Prior to the flip angle train, an excitation pulse of angle_ex_rad degrees
    is applied in the Y direction. The flip angle train is then applied in the X direction.

    INPUT:
        angles_rad = array of flip angles in radians equal to echo train length
        TE = echo time/spacing
        T1 = T1 value in seconds
        T2 = T2 value in seconds

    OUTPUT:
        Mxy = Transverse magnetization at each echo time
        Mz = Longitudinal magnetization at each echo time

    """
    batch_size = T2.shape[0]
    T = angles_rad.shape[1]
    Mxy = torch.zeros((batch_size, T, 1),
                      requires_grad=False, device=T2.device)
    Mz = torch.zeros((batch_size, T, 1), requires_grad=False, device=T2.device)
    P = torch.zeros((batch_size, 3, 2*T+1),
                    dtype=torch.float32, device=T2.device)
    P[:, 2, 0] = 1.
    try:
        B1 = B1[0]
    except:
        pass

    # pre-scale by B1 homogeneity
    angle_ex_rad = B1 * angle_ex_rad
    angles_rad = B1 * angles_rad

    P = rf_ex(P, angle_ex_rad)  # initial tip
    
    # Simulate the initial TE1 separately
    EE = relax_mat(first_te/2., T1, T2)
    E1 = torch.exp(-first_te/2./T1)
    RR = 1 - E1
    init_matrix = get_precomputed_matrices(batch_size, angles_rad[:,0], 1)
    
    P = FSE_TE(P, T1, T2, 0, EE, RR, init_matrix)
    Mxy[:, 0, 0] = P[:, 0, 0]
    Mz[:, 0, 0] = P[:, 2, 0]
    
    # Simulate the rest of the echo train
    EE = relax_mat(tau/2., T1, T2)
    E1 = torch.exp(-tau/2./T1)
    RR = 1 - E1
    matrices = get_precomputed_matrices(batch_size, angles_rad[:,:-1], T-1)
    
    for i in range(T-1):           
        P = FSE_TE(P, T1, T2, i, EE, RR, matrices)
        Mxy[:, i+1, 0] = P[:, 0, 0]
        Mz[:, i+1, 0] = P[:, 2, 0]

    return Mxy, Mz


def SE_sim(angle_ex_rad, angles_rad, first_te, tau, T1, T2, TR, B1=1.):
    """Simulate Spin-Echo CPMG sequence with specific flip angle train.
    Prior to the flip angle train, an excitation pulse of angle_ex_rad degrees
    is applied in the Y direction. The flip angle train is then applied in the X direction.
    
    INPUT:
        angles_rad = array of flip angles in radians equal to echo train length
        FIRST_TE = echo time
        TAU = echo time/spacing
        T1 = T1 value in seconds
        T2 = T2 value in seconds
    """
    Mxy = FSE_signal2_ex(angle_ex_rad, angles_rad, first_te, tau, T1, T2, B1=B1)[0]
    # par = 1 - torch.exp(-(TR - TE)/T1) # original
    # par = 1 - torch.exp(-TR/T1) # Moved it to create_met2_design_matrix_epg_gpu function
    return Mxy # * par.float()

