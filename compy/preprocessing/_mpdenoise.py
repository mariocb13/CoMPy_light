import multiprocessing
import os

import nibabel as nib
import numpy as np
from dipy.denoise.localpca import mppca
from joblib import Parallel, delayed
from tqdm import tqdm

from ._preprocessing import Preprocess
from ..utils import DEFAULT

class tMPPCA(Preprocess):
    '''
    MP-PCA based denoising of multidimensional (tensor structured) data.

    Olesen, JL, Ianus, A, Østergaard, L,
    Shemesh, N, Jespersen, SN. Tensor denoising of multidimensional MRI data.
    Magn Reson Med. 2022; 1- 13. doi:10.1002/mrm.29478

    Parameters
    ----------
    window : list of int, optional
        The size of the local patch to be taken around each voxel (in voxels).
        Default: [5,5,5] (denoise in blocks of 5x5x5 voxels).
    fmask : str, optional
        Path to a mask file. If provided, the denoising is only performed within the mask.
    '''
    
    step_key = 'D'
    accepts_mask = True
        
    def __init__(self, window=[5,5,5], fmask = None):
        self.window = window
        self.fmask = fmask

    def get_parameters(self):
        params = {'window': self.window}
        return params
    
    def apply(self, in_path, output_dir, fmask = None):
        """
        Perform the tMPPCA denoising.

        Parameters
        ----------
        in_path : str
            The path to the input image.
        output_dir : str
            The output directory.
        fmask : str, optional
            The path to a mask image. If provided, the denoising is only performed within the mask.

        Returns
        -------
        output_file : str
            The path to the denoised image.
        """
        import matlab.engine

        if os.path.isdir(in_path):
            raise IsADirectoryError
        if fmask:
            self.fmask = fmask

        eng = matlab.engine.start_matlab("-nodisplay -nosplash -nodesktop")
        eng.cd(DEFAULT.matlab_dir)

        proxy = nib.load(in_path)
        data = np.asanyarray(proxy.dataobj)

        data.astype(np.csingle) # convert to single precision to avoid memory issues
        if np.iscomplexobj(data):
            data_mat = matlab.single(data.tolist(), is_complex=True)
        else:
            data_mat = matlab.single(data.tolist())

        proxy.uncache()

        if self.fmask:
            proxy_mask = nib.load(self.fmask)
            mask = np.array(proxy_mask.dataobj).astype('bool')
            mask_mat = matlab.logical(mask.tolist())
            denoised = eng.tMPPCA(data_mat, matlab.single(self.window), "mask", mask_mat, nargout=1)
        else:
            denoised = eng.tMPPCA(data_mat, matlab.single(self.window), nargout=1)

        eng.quit()
        denoised_py = np.array(denoised)
        output_file = self.get_output_name(in_path, output_dir)
        nib.save(nib.Nifti1Image(denoised_py, proxy.affine), output_file)
        return output_file

class MPPCA_Does(Preprocess):
    '''
    MP-PCA based denoising of multidimensional data.

    Does, MD al. Evaluation of principal component analysis image
    denoising on multi‐exponential MRI relaxometry.
    Magn Reson Med. 2019; 81: 3503– 3514. https://doi.org/10.1002/mrm.27658

    Parameters
    ----------
    window : list of int, optional
        The size of the local patch to be taken around each voxel (in voxels).
        Default: [5,5,5] (denoise in blocks of 5x5x5 voxels).
    fmask : str, optional
        Path to a mask file. If provided, the denoising is only performed within the mask.
    '''
    
    step_key = 'D'
    accepts_mask = True
        
    def __init__(self, window=[5,5,5], fmask = None):
        self.window = window
        self.fmask = fmask

    def get_parameters(self):
        params = {'window': self.window}
        return params
    
    def apply(self, in_path, output_dir, fmask = None):
        """
        Perform the MPPCA denoising.

        Parameters
        ----------
        in_path : str
            The path to the input image.
        output_dir : str
            The output directory.

        Returns
        --------
        output_file : str
            The path to the denoised image.
        """
        import matlab.engine

        if os.path.isdir(in_path):
            raise IsADirectoryError
        if fmask:
            self.fmask = fmask

        eng = matlab.engine.start_matlab("-nodisplay -nosplash -nodesktop")
        eng.cd(DEFAULT.matlab_dir)

        proxy = nib.load(in_path)
        data = np.asanyarray(proxy.dataobj)

        data.astype(np.csingle) # convert to single precision to avoid memory issues
        if np.iscomplexobj(data):
            data_mat = matlab.single(data.tolist(), is_complex=True)
        else:
            data_mat = matlab.single(data.tolist())

        proxy.uncache()

        if self.fmask:
            proxy_mask = nib.load(self.fmask)
            mask = np.array(proxy_mask.dataobj).astype('bool')
            mask_mat = matlab.logical(mask.tolist())
            denoised = eng.MPPCA(data_mat, matlab.single(self.window), mask_mat, nargout=1)
        else:
            denoised = eng.MPPCA(data_mat, matlab.single(self.window), nargout=1)

        eng.quit()
        denoised_py = np.array(denoised)
        output_file = self.get_output_name(in_path, output_dir)
        nib.save(nib.Nifti1Image(denoised_py, proxy.affine), output_file)
        return output_file
    
class MPPCA_dipy(Preprocess):
    """
    A Python wrapper for the Dipy MPPCA denoising.
    Reference: 
        https://dipy.org/documentation/1.6.0./reference/dipy.denoise/#dipy.denoise.localpca.mppca
    
    Inputs are a 4D image with dimentions (X x Y x Z x N)
    
    Parameters
    ----------
    patch_radius : int, optional
        The radius of the local patch to be taken around each voxel (in voxels).
        Default: 2 (denoise in blocks of 5x5x5 voxels).
    return_denoised : bool, optional
        Whether to return the path to the denoised array. Default: True.
    fmask : str, optional
        Path to a binary mask to be used for denoising. Default: None.
    return_noisemap : bool, optional
        Whether to return the path to the noise variance map. Default: False.
    """

    step_key = 'D'
    accepts_mask = True
        
    def __init__(self, patch_radius=2, return_denoised = True, fmask = None, return_noisemap = False):
        self.patch_radius = patch_radius
        self.return_denoised = return_denoised
        self.return_noisemap = return_noisemap
        self.fmask = fmask

    def get_parameters(self):
        params = {'patch_radius': self.patch_radius}
        return params
    
    def apply(self, in_path, output_dir, fmask = None):
        """
        Perform the MPPCA denoising.

        Parameters
        ----------
        in_path : str
            The path to the input image.
        output_dir : str
            The output directory.
        fmask : str, optional
            The path to a mask image. If provided, the denoising is only performed within the mask.

        Returns
        -------
        output_file : str
            The path to the denoised image.
        """

        if os.path.isdir(in_path):
            raise IsADirectoryError
        if fmask:
            self.fmask = fmask
                
        proxy = nib.load(in_path)
        data = np.asanyarray(proxy.dataobj)
        if self.fmask:
            mask = np.asanyarray(nib.load(self.fmask).dataobj)
        else:
            mask = None
        
        mask = mask.astype('bool') if mask is not None else None
        
        if self.return_noisemap:
            denoised_arr, sigma = mppca(data, mask=mask, patch_radius=self.patch_radius, return_sigma=True)
        else:
            denoised_arr = mppca(data, mask=mask, patch_radius=self.patch_radius, return_sigma=False)
        
        denoised_path = self.get_output_name(in_path, output_dir)
        nii = nib.Nifti1Image(denoised_arr, affine = None, header = proxy.header)
        nib.save(nii, denoised_path)    
        
        if self.return_noisemap:
            noisemap_path = os.path.join(output_dir, "noise_variance.nii.gz")
            nii = nib.Nifti1Image(sigma, affine = proxy.affine)
            nib.save(nii, noisemap_path)
              
        output = None
        if self.return_denoised and self.return_noisemap:
            output = (denoised_path, noisemap_path)
        elif self.return_denoised:
            output = (denoised_path)
        elif self.return_noisemap:
            output = (noisemap_path)
        return output
        
class MPPCA_Veraart(Preprocess):
    """
    A Python class containing an implimentation of MPPCA denoising.
    
    By default we denoise using a 5x5x5 box kernel.

    Inputs are a 4D image with dimentions (X x Y x Z x N)
    
    Usage:
    from preprocessing import MPPCA_Veraart
    mp = MPPCA(kernel='5,5,5')
    imgdn, sigma, nparameters = mp.apply(img_path, output_dir)
    
    Modified from:
        https://github.com/NYU-DiffusionMRI/mppca_denoise

    REFERENCES
    Veraart, J.; Fieremans, E. & Novikov, D.S. Diffusion MRI noise mapping
    using random matrix theory Magn. Res. Med., 2016, early view, doi:
    10.1002/mrm.26059
    """
    
    step_key = 'D'
    accepts_mask = False

    def __init__(self, kernel='5,5,5', return_denoised = True, return_noisemap = False):
        self.kernel_str = kernel
        self.return_denoised = return_denoised
        self.return_noisemap = return_noisemap

    def get_parameters(self):
        params = {'kernel': self.kernel}
        return params
    
    def pad(self, dwi):
        sx, sy, sz, N = dwi.shape

        if self.kernel_str is None:
            kernel = np.array([[5,5,5]])
        else:
            kernel = np.array([np.fromstring(self.kernel_str, sep=',')])
        kernel = kernel+np.mod(kernel,2)-1
        self.kernel = kernel.astype(int)
        k = self.kernel // 2

        pwidth = (k[0,0], k[0,0]), (k[0,1], k[0,1]), (k[0,2],k[0,2]), (0,0)
        
        self.pwidth = pwidth
        self.dwi_tmp = np.pad(dwi, pad_width=pwidth, mode='wrap')
    
    def boxpatch(self, coords):
        # extracts a patch of size kx x ky x kz from the padded input at specified coords
        k = ((self.kernel-1)/2).astype(int)
        kx = k[0,0]
        ky = k[0,1]
        kz = k[0,2]
        X = self.dwi_tmp[coords[0]-kx:coords[0]+kx+1, coords[1]-ky:coords[1]+ky+1, coords[2]-kz:coords[2]+kz+1, :]
        return X

    def unpad(self, x, pad_width):
        slices = []
        for c in pad_width:
            e = None if c[1] == 0 else -c[1]
            slices.append(slice(c[0], e))
        return x[tuple(slices)]

    def sample(self, mask):
        # outputs a grid x, y, z of which coordinates to loop over when processing
        k = ((self.kernel-1)/2).astype(int)
        kx = k[0,0]; 
        ky = k[0,1]; 
        kz = k[0,2]; 
        sx, sy, sz = mask.shape
        mask[:kx,:,:] = 0
        mask[sx-kx:,:,:] = 0
        mask[:,:ky,:] = 0
        mask[:,sy-ky:,:] = 0
        mask[:,:,:kz] = 0
        mask[:,:,sz-kz:] = 0
        self.mask = mask
        x, y, z = np.where(mask==1)
        return x.astype(int), y.astype(int), z.astype(int)

    def denoise(self, coords, M, N, centering=0):
        X = self.boxpatch(coords)
        X = X.reshape((M, N))
        R = np.min((M, N)).astype(int)
        
        flip = False
        if M < N:  
            flip = True
            X = X.T
            M = X.shape[0]
            N = X.shape[1]
        
        if centering:
            colmean = np.mean(X, axis=0)
            X = X - np.tile(colmean, (M, 1))

        try:
            u,vals,v = np.linalg.svd(X, full_matrices=False)
            vals_orig = vals
            vals = (vals**2)/N

            csum = np.cumsum(vals[R-centering-1:None:-1])
            sigmasq_1 = csum[R-centering-1:None:-1]/range(R-centering, 0, -1)

            gamma = (M-np.array(range(0, R-centering)))/N
            rangeMP = 4*np.sqrt(gamma[:])
            rangeData = vals[0:R-centering]-vals[R-centering-1]
            sigmasq_2 = rangeData/rangeMP

            t = np.where(sigmasq_2 < sigmasq_1)
            t = t[0][0]
            sigma = np.sqrt(sigmasq_1[t])
            
            vals[t:R] = 0
            s = np.matrix(u) * np.diag(np.sqrt(N*vals)) * np.matrix(v)   

            if flip:
                s = s.T
                M = X.shape[1]
                N = X.shape[0]
            if centering:
                s = s + np.tile(colmean, (M, 1))
            signal = np.squeeze(s[M//2, :])

        except:
            sigma = np.nan
            if flip:
                X = X.T
                M = X.shape[1]
                N = X.shape[0]
            signal = np.squeeze(X[M//2, :])
            t = R
        npars = t
        return signal, sigma, npars

    def apply(self, in_path, output_dir):
        """
        Perform the MPPCA denoising.

        Parameters
        ----------
        in_path : str
            The path to the input image.
        output_dir : str
            The output directory.

        Returns
        -------
        output_file : str
            The path to the denoised image.
        """
        if os.path.isdir(in_path):
            raise IsADirectoryError

        dwi_proxy = nib.load(in_path)
        dwi = np.asanyarray(dwi_proxy)
        self.pad(dwi) # creates dwi_tmp

        sx, sy, sz, N = self.dwi_tmp.shape
        
        mask = np.ones((sx,sy,sz))
        x, y, z = self.sample(mask)
        xsize = int(x.size)
        coords = np.vstack((x,y,z))

        centering = 0
        M = np.prod(self.kernel).astype(int)

        #print('...denoising')
        inputs = tqdm(range(0, xsize))
        num_cores = multiprocessing.cpu_count()
        
        # parallel
        signal, sigma, npars = zip(*Parallel(n_jobs=num_cores, prefer='processes')\
            (delayed(self.denoise)(coords[:,i], M, N, centering=centering) for i in inputs))
        
        # serial
        # for t in inputs:
        #     a, b, c = self.denoise(coords[:,t], M, N, centering=centering)
           
        # reconstruct original data matrix
        Sigma = np.zeros((sx, sy, sz))
        Npars = np.zeros((sx, sy, sz))
        Signal = np.zeros((sx, sy, sz, N))
        for nn in range(0, xsize):
            Sigma[x[nn], y[nn], z[nn]] = sigma[nn]
            Npars[x[nn], y[nn], z[nn]] = npars[nn]
            Signal[x[nn], y[nn], z[nn], :] = signal[nn]

        # Signal = Signal[:,:, 2: 2+self.origsz, :]
        # Sigma =  Sigma[:,:, 2: 2+self.origsz]
        # Npars = Npars[:,:, 2: 2+self.origsz]

        Signal = self.unpad(Signal, self.pwidth)
        Npars = self.unpad(Npars, self.pwidth[:][:-1])
        Sigma = self.unpad(Sigma, self.pwidth[:][:-1])

        denoised_path = self.get_output_name(in_path, output_dir)
        noisemap_path = os.path.join(output_dir, "noise_variance.nii.gz")

        nii = nib.Nifti1Image(Signal, affine = dwi_proxy.affine)
        nib.save(nii, denoised_path)
        nii = nib.Nifti1Image(Sigma, affine = dwi_proxy.affine)
        nib.save(nii, noisemap_path)

        output = None
        if self.return_denoised and self.return_noisemap:
            output = (denoised_path, noisemap_path)
        elif self.return_denoised:
            output = (denoised_path)
        elif self.return_noisemap:
            output = (noisemap_path)
        return output
