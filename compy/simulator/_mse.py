import numpy as np
import numpy.matlib as npm
from scipy.sparse import lil_matrix
from ._noise import add_rician

class MSE():
    '''
    Multi-echo signal simulator for multi-compartment T2 decay models.
    
    Parameters
    ----------
    T2 : numpy.ndarray
        T2 decay time in seconds.
    s : numpy.ndarray
        Ampitude of the compartments
    t : numpy.ndarray
        Echo times in seconds. If theta is different than 180, the echo times must be equally spaced.
    theta : float
        Flip angle of the refocusing pulse in degrees.
    SNR : float
        Signal-to-noise ratio as a ratio of the signal amplitude to the noise standard deviation.
    nRuns : int, optional
        Number of trials to simulate. The default is 1.
        
    Examples
    --------
    >>> import numpy as np
    >>> from CoMPy.simulator import MSE
    
    >>> T2 = np.array([20, 40])*1e-3
    >>> s = np.array([0.3, 0.7])
    >>> t = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])*1e-3
    >>> theta = 180
    >>> SNR = 100
    >>> nRuns = 1
    
    >>> simulator = MSE(T2, s, t, theta, SNR, nRuns)
    >>> signal_compartments, signal_clean, signal_noisy, noise = simulator.apply()
    '''

    def __init__(self, T2, s, t, theta, SNR, nRuns=1) -> None:
        self.T2 = T2
        self.s = s
        self.t = t
        self.theta = theta
        self.SNR = SNR
        self.nRuns = nRuns

    def _EPGdecaycurve(self, theta, T2, TE, N, T1=1):
        """
        Assumes a CPMG condition
        
        Note: It assumes equally spaced 

        Parameters
        ----------
        theta : float
            Flip angle of the refocusing pulse in degrees.
        T2 : float
            T2 decay time in seconds.
        TE : float
            Echo time in seconds.
        N : int
            Number of refocusing pulses.
        T1 : float, optional
            T1 decay time in seconds. The default is 1.

        Returns
        -------
        EchoAmp : np.ndarray
            Echo amplitude as a function of the number of refocusing pulses.
        """

        # Compute rotation matrix in terms of coherence state
        Rot = np.array([[np.cos(np.deg2rad(theta/2))**2, np.sin(np.deg2rad(theta/2))**2, -1j*np.sin(np.deg2rad(theta))],
                        [np.sin(np.deg2rad(theta/2))**2, np.cos(np.deg2rad(theta/2))** 2, 1j*np.sin(np.deg2rad(theta))],
                        [-0.5j*np.sin(np.deg2rad(theta)), 0.5j*np.sin(np.deg2rad(theta)), np.cos(np.deg2rad(theta))]])

        # Initialize vector to track echo amplitude
        echoAmp = np.zeros(N)

        # Initialize magnetization phase state vector (MPSV) and set all magnetization in the F1 state.
        M = np.zeros(3*N, dtype='complex128')
        M[0] = np.exp(-(TE/2)/T2)

        # Compute relaxation and transition matrix, E
        # same as T*E in Prasloski et al.

        RelTrans = lil_matrix((3*N, 3*N))
        E2 = np.exp(-TE/T2)
        E1 = np.exp(-TE/T1)
        RelTrans[0, 1] = E2
        for ke in range(1, N):
            RelTrans[3*ke-2, 3*ke+1] = E2
            RelTrans[3*ke+0, 3*ke-3] = E2
            RelTrans[3*ke-1, 3*ke-1] = E1

        BigRot = lil_matrix((3*N, 3*N), dtype='complex128')
        for kn in range(1, N+1):
            BigRot[3*kn-3: 3*kn, 3*kn-3:3*kn] = Rot

        # Apply first refocusing pulse and get first echo amplitude
        M[:3] = Rot @ M[:3] # Rot.dot(M[:3])
        echoAmp[0] = abs(M[1])*np.exp(-(TE/2)/T2)

        # Apply relaxation matrix
        M = RelTrans @ M

        # Perform flip-relax sequence ETL-1 times
        for ke in range(1, N):
            # Perform the flip
            M = BigRot @ M

            # Record the magnitude of the population of F1* as the echo amplitude and allow for relaxation
            echoAmp[ke] = abs(M[1])*np.exp(-(TE/2)/T2)

            # Allow time evolution of magnetization between pulses
            M = RelTrans @ M

        return echoAmp

    def apply(self):
        '''
        Execute the simulation.
        
        Returns
        -------
        signal_compartments : numpy.ndarray (number_of_echo_times, number_of_compartments)
            Signal from each compartment.
        signal_clean : numpy.ndarray (number_of_echo_times, number_of_compartments)
            Signal from all compartments.
        signal_noisy : numpy.ndarray (number_of_echo_times, number_of_runs)
            Signal from all compartments with added noise.
        noise : numpy.ndarray (number_of_echo_times, number_of_runs)
            Noise added to the signal.
        '''
        
        # Build the A-matrix for a given theta
        N = len(self.t)
        K = self.T2.shape[0]
        A = np.zeros((N, K))

        if self.theta == 180:
            A[:, 0:K] = np.exp(np.einsum('i,j->ij', -self.t, 1/self.T2))
        else:
            for k in range(K):
                TE = self.t[1] - self.t[0]
                A[:, k] = self._EPGdecaycurve(self.theta, self.T2[k], TE, N)

        signal_compartments = np.einsum('ij,j->ij', A, self.s) # Compartment contribution = A*self.s
        signal_clean = np.einsum('ij,j->i', A, self.s) # Total signal = A @ self.s

        # Add noise
        if self.SNR > 0:
            sigma = 1/self.SNR
            signal_noisy = npm.repmat(signal_clean, self.nRuns, 1)
            signal_noisy, noise = add_rician(signal_noisy, sigma)

        return signal_compartments, signal_clean, signal_noisy, noise


class MSE_bicomparmental(MSE):
    '''
    Multi-echo signal simulator for multi-compartment T2 decay models.
    It uses a SNR measured at a SNR_t time point to simulate the signal.
    
    Parameters
    ----------
    T2 : np.ndarray
        T2 decay times in seconds.
    MWF : float
        Myelin water fraction.
    t : np.ndarray
        Echo times in seconds.
    theta : float
        Flip angle of the refocusing pulse in degrees.
    SNR : float
        Signal-to-noise ratio.
    SNR_t : float
        Time point at which the SNR is measured.
    nRuns : int, optional
        Number of runs. The default is 1.
        
    Example
    -------
    >>> import numpy as np
    >>> from CoMPy.simulator import MSE_bicomparmental
    
    >>> T2 = np.array([20, 40])*1e-3
    >>> s = np.array([0.3, 0.7])
    >>> echo_spacing = 6.3*1e-3
    >>> t = np.arange(32) * echo_spacing
    >>> theta = 180
    >>> SNR = 100
    >>> nRuns = 1
    
    >>> simulator = MSE_bicomparmental(T2, s, t, theta, SNR, nRuns)
    >>> signal_compartments, signal_clean, signal_noisy, noise = simulator.apply()
    '''
    
    def __init__(self, T2, MWF, t, theta, SNR, SNR_t, nRuns=1) -> None:

        s1 = 1./(np.exp(-SNR_t/T2[0]) + (1-MWF)/MWF*np.exp(-SNR_t/T2[1]))
        s2 = s1*(1-MWF)/MWF
        s = np.array([s1, s2])

        super().__init__(T2, s, t, theta, SNR, nRuns)

    def apply(self):
        return super().apply()