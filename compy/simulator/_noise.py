import numpy as np
from numpy.random import Generator, PCG64

def add_rician(signal, sigma):
    '''
    Add Rician noise to a signal.
    
    Parameters
    ----------
    signal : numpy.ndarray
        Signal to which noise is added.
    sigma : float
        Standard deviation of the noise.
        
    Returns
    -------
    r : numpy.ndarray
        Signal with Rician noise added.
    noise : numpy.ndarray
        Noise added to the signal.
    '''
    rng = Generator(PCG64())

    x = rng.normal(loc = 0, scale = sigma, size = signal.shape) + signal
    y = rng.normal(loc = 0, scale = sigma, size = signal.shape)
    r = np.sqrt(x**2 + y**2)
    noise = r - signal
    
    return r, noise

def add_gaussian(signal, sigma):
    '''
    Add Gaussian noise to a signal.
    
    Parameters
    ----------
    signal : numpy.ndarray
        Signal to which noise is added.
    sigma : float
        Standard deviation of the noise.
        
    Returns
    -------
    r : numpy.ndarray
        Signal with Gaussian noise added.
    noise : numpy.ndarray
        Noise added to the signal.
    '''
    rng = Generator(PCG64())
    
    noise = rng.normal(loc = 0, scale = sigma, size = signal.shape)
    r = signal + noise
    
    return r, noise