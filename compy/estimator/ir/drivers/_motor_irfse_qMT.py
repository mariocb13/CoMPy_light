import time

import numpy as np
import nibabel as nib
from scipy.optimize import least_squares

from tqdm import tqdm

def sir(X, ti, td):
    """
    Function sir(X,ti,td) solves 2-compartment bloch equations
    compatible with Selective Inversion Recovery qMT analysis
    X[0] = signal of the free water pool 
    X[1] = signal of the bound water pool 
    X[2] = exchange rate from macro to water pools (Hz)
    X[3] = R1 of free water (Hz)
    X[4] = inversion efficiency 
    ti = list of inversion times
    td = a single delay time. tr = ti+td
    R1 of the bound pool is assumed to be 1 Hz
    """

    Moa = X[0]  # free water pool
    Mob = X[1]  # macro pool 
    kba = X[2]  # exchange rate from macro to water
    R1a = X[3]  # R1 of free water (aka the measured R1)
    R1b = 1  # R1 of bound water, assumed to be 1 /s.
    alpha_a = X[4]  # inv efficiency 
    alpha_b = 0.83

    Mo = np.array([Moa, Mob])
    kab = kba * Mob / Moa
    L1 = np.array([[-(R1a + kab), kba], [kab, -(R1b + kab)]])

    N = len(ti)
    Mz = np.zeros(N)
    R = np.array([[alpha_a, 0], [0, alpha_b]])

    # pre-computations. This is essentially the eigenvalue & eigenvector 
    # calculation of expmdemo3. 'edit expmdemo3' for details
    D0, V0 = np.linalg.eig(L1)
    expm_L1TD = V0 @ np.diag(np.exp(D0 * td)) @ np.linalg.inv(V0)

    M1 = Mo - R @ (Mo - expm_L1TD @ Mo)

    for kt in range(N):
        expm_L1t = V0 @ np.diag(np.exp(D0 * ti[kt])) @ np.linalg.inv(V0)
        Z = Mo - expm_L1t @ M1
        Mz[kt] = abs(Z[0])

    return Mz

def setoptions(init=None, output=None):

    if init is None or not init:
        init = {
            'b0': lambda sig: [np.max(sig), np.max(sig) / 10, 25, 2, np.max([-1, -sig[0] / sig[-1]])],
            'lb': lambda sig: [0, 0, 2, 0, -1],
            'ub': lambda sig: [np.inf, np.inf, 200, np.inf, 1]
        }

    if output is None:
        output = {'M0a': [], 'M0b': [], 'BPF': [], 'T1': [], 'inv_eff': [], 'fitting': []}

    return init, output

def fit_qmt(path_to_data, inversion_time_array, delay_time, path_to_mask = None, **kwargs):
    init_default, output = setoptions(**kwargs)

    data = nib.load(path_to_data).get_fdata()
    mask = nib.load(path_to_mask).get_fdata()

    sz = data.shape

    # load in the needed parameters
    ti = inversion_time_array  # sec
    td = delay_time            # sec

    if len(ti) < 6:
        raise ValueError('There are not enough inversion times in this datatset for MTIR analysis')

    if len(ti) != sz[-1]:
        raise ValueError('The number of inversion times does not match the dataset dimenions. Inversion times should be the last dimension of the dataset.')

    # define a mask if one is not given
    if path_to_mask:
        mask = nib.load(path_to_mask).get_fdata()
        mask = np.squeeze(mask)

        # apply the mask across all non-MT dimensions
        mask = np.multiply(mask, np.ones(sz[:-1]))
    else:
        mask = np.squeeze(np.ones(sz[:-1]))

    # initialize the output dimensions
    M0a = np.zeros(np.size(mask))
    M0b = np.zeros(np.size(mask))
    PSR = np.zeros(np.size(mask))
    BPF = np.zeros(np.size(mask))
    kmf = np.zeros(np.size(mask))
    T1 = np.zeros(np.size(mask))
    inv_eff = np.zeros(np.size(mask))

    tot_evals = np.sum(mask)
    evals = 0

    # make the MT dimension the first index.
    data = np.transpose(data, [np.ndim(data) - 1] + list(range(np.ndim(data) - 1)))
    data = np.reshape(data, [sz[-1], np.prod(sz[:-1])])
    fitting = np.zeros(np.shape(data))

    # idx = list(range(np.ndim(dset[name])))
    # data = np.transpose(dset[name], [idx[mtDim]] + idx[~mtDim])
    # fitting = np.zeros(np.shape(data))

    print(f'{0:.0f} % done...')
    start_time = time.time()

    mask_flat = np.reshape(mask, -1)
    for n in tqdm(range(np.size(mask_flat))):
        if mask_flat[n]:
            sig = np.squeeze(np.abs(data[:, n]))

            # MDD prior version did not allow user to pass in the init vals
            if 'init' in locals():
                b0 = kwargs['init']['b0']
                lb = kwargs['init']['lb']
                ub = kwargs['init']['ub']
            else:
                # initial guess & bounds
                b0 = init_default['b0'](sig)
                lb = init_default['lb'](sig)
                ub = init_default['ub'](sig)

            # fit the data
            res = least_squares(lambda x: sir(x, np.transpose(ti), td) - sig, b0, bounds=(lb, ub))

            # compute output parameters
            M0a[n] = res.x[0]
            M0b[n] = res.x[1]
            PSR[n] = res.x[1] / res.x[0]
            BPF[n] = res.x[1] / (res.x[0] + res.x[1])
            kmf[n] = res.x[2]
            T1[n] = 1 / res.x[3]
            inv_eff[n] = res.x[4]
            fitting[:, n] = sir(res.x, np.transpose(ti), td)

            evals += 1
            if evals % round(tot_evals / 20) == 0:
                step_time = time.time() - start_time
                print(f'{evals / tot_evals * 100:.0f} % done, 5% step time = {step_time:.4f} s...')
                start_time = time.time()

    outfields = list(output.keys())
    Nout = len(outfields)

    qMTout = {}
    if 'M0a' in output:
        qMTout['M0a'] = np.reshape(M0a, sz[:-1])
    if 'M0b' in output:
        qMTout['M0b'] = np.reshape(M0b, sz[:-1])
    if 'PSR' in output:
        qMTout['PSR'] = np.reshape(PSR, sz[:-1])
    if 'BPF' in output:
        qMTout['BPF'] = np.reshape(BPF, sz[:-1])
    if 'kmf' in output:
        qMTout['kmf'] = np.reshape(kmf, sz[:-1])
    if 'T1' in output:
        qMTout['T1']  = np.reshape(T1, sz[:-1])
    if 'inv_eff' in output:
        qMTout['inv_eff'] = np.reshape(inv_eff, sz[:-1])
    if 'fitting' in output:
        qMTout['fitting'] = np.reshape(fitting, sz)


    return qMTout


