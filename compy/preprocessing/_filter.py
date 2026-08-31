"""
Classes for smoothing image data using various filters.
They inherit from a generic Filter class.
"""

from abc import abstractmethod
import copy
import os
import nibabel as nib
import numpy as np
from numpy.polynomial.polynomial import Polynomial
from scipy.ndimage import gaussian_filter
from scipy.ndimage import median_filter


from ._preprocessing import Preprocess

class Filter(Preprocess):
    step_key = 'D'
    accepts_mask = True

    def __init__(self, ndims = 3, fmask = None):
        self.ndims = ndims
        self.fmask = fmask

    def get_parameters(self):
        return copy.deepcopy(self.__dict__)
    
    @abstractmethod
    def filter(self, data, mask):
        raise NotImplementedError
    
    def _expand_dims_to_match(A, B):
        # Calculate the difference in dimensions between A and B
        dims_diff = A.ndim - B.ndim
        
        # If B has fewer dimensions than A, expand B's dimensions by the end
        if dims_diff > 0:
            B_expanded = np.expand_dims(B, axis=tuple(range(B.ndim, B.ndim + dims_diff)))
        else:
            # If B has the same number of dimensions as A, no expansion is needed
            B_expanded = B
        
        return B_expanded

    def apply(self, in_path, output_dir, fmask = None):

        if os.path.isdir(in_path):
            raise IsADirectoryError
        
        proxy = nib.load(in_path)
        data = np.asanyarray(proxy.dataobj)

        if fmask:
            self.fmask = fmask
        if not self.fmask:
            self.fmask = np.ones(data.shape[:self.ndims], dtype=bool)

        mask = np.asanyarray(nib.load(self.fmask).dataobj)

        # If the ndims of the mask is less than the ndims of the data, add dimensions to the mask
        mask = self._expand_dims_to_match(data, mask)
        
        output_data = self.filter(data, mask)
        output_proxy = nib.Nifti1Image(output_data, proxy.affine, proxy.header)
        output_file = self.get_output_name(in_path, output_dir)
        nib.save(output_proxy, output_file)
        return output_file

class GaussianFilter(Filter):
    """
    Wrapper for scipy.ndimage.gaussian_filter
    """
    def __init__(self, sigma, ndims = 3, fmask = None, **kwargs):
        """
        Parameters
        ----------
        sigma : float
            Standard deviation for the Gaussian kernel
        ndims : int
            Number of dimensions in the data
        fmask : str
            Path to a mask file to apply to the data
        kwargs : dict
            Additional keyword arguments to pass to the filter function
        """
        super().__init__(ndims = ndims, fmask = fmask)
        self.sigma = sigma
        self.kwargs = kwargs

    def filter(self, data, mask):
        filtered_data = gaussian_filter(data, self.sigma, **self.kwargs)
        filtered_data[~mask] = 0
        return filtered_data

class MedianFilter(Filter):
    """
    Wrapper for scipy.ndimage.median_filter
    """

    def __init__(self, ndims=3, fmask=None, **kwargs):
        """
        Parameters
        ----------
        ndims : int
            Number of dimensions in the data
        fmask : str
            Path to a mask file to apply to the data
        kwargs : dict
            Additional keyword arguments to pass to the filter function
        """
        super().__init__(ndims, fmask)
        self.kwargs = kwargs

    def filter(self, data, mask):
        filtered_data = median_filter(data, **self.kwargs)
        filtered_data[~mask] = 0
        return filtered_data
    
class PolynomialFilter(Filter):
    """
    Fit a polynomial to the data. If data is 2D, a 2D polynomial is fit. If data is 3D, a 3D polynomial is fit.
    """

    def __init__(self, order = 5, ndims = 3, fmask = None, **kwargs):
        """
        Parameters
        ----------
        order : int
            Order of the polynomial to fit
        ndims : int
            Number of spatial dimensions in the data
        fmask : str
            Path to a mask file to apply to the data
        kwargs : dict
            Additional keyword arguments to pass to the filter function
        """
        super().__init__(ndims = ndims, fmask = fmask)
        self.order = order
        self.kwargs = kwargs

    def _poly_fit_2d(self, data, order, mask=None):
        ny, nx = data.shape
        y, x = np.mgrid[:ny, :nx]

        if mask is not None:
            x = x[mask]
            y = y[mask]
            data = data[mask]

        coeffs = Polynomial.fit(np.vstack((x.flatten(), y.flatten())).T, data.flatten(), deg=order)
        fitted = coeffs(np.vstack((x.flatten(), y.flatten())).T).reshape(-1)

        if mask is not None:
            result = np.zeros_like(data)
            result[mask] = fitted
            return result
        else:
            return fitted.reshape(ny, nx)

    def _poly_fit_3d(self, rawmap, order=5, mask=None, bound_factor=1):
        if rawmap.ndim != 3:
            raise ValueError('Raw Maps should be 3D')
        
        if mask is None:
            mask = np.ones_like(rawmap, dtype=bool)
        
        N_raw = rawmap.shape
        roi_idx = np.where(mask)
        full_idx = np.indices(N_raw).reshape(3, -1).T
        
        xspace = np.linspace(-bound_factor, bound_factor, N_raw[1])
        yspace = np.linspace(-bound_factor, bound_factor, N_raw[0])
        zspace = np.linspace(-bound_factor, bound_factor, N_raw[2])
        
        X, Y, Z = np.meshgrid(xspace, yspace, zspace, indexing='ij')
        
        rimg = rawmap[roi_idx]
        
        if isinstance(order, int):
            order_list = np.arange(order + 1)
        else:
            order_list = np.array(order)
        
        Col = sum(1 for _ in range(len(order_list)) for _ in range(len(order_list)) for _ in range(len(order_list)))
        
        A = np.zeros((len(roi_idx[0]), Col))
        A_all = np.zeros((np.prod(N_raw), Col))
        
        col = 0
        for x_order in order_list:
            for y_order in order_list:
                for z_order in order_list:
                    A[:, col] = (X[roi_idx]**x_order) * (Y[roi_idx]**y_order) * (Z[roi_idx]**z_order)
                    A_all[:, col] = (X.ravel()**x_order) * (Y.ravel()**y_order) * (Z.ravel()**z_order)
                    col += 1
        
        coeffs = np.linalg.lstsq(A, rimg, rcond=None)[0]
        
        output = np.zeros(N_raw)
        output[roi_idx] = A @ coeffs
        
        output_all = A_all @ coeffs
        output_all = output_all.reshape(N_raw)
        
        return output, output_all

    def filter(self, data, mask):
        if self.ndims == 2:
            return self._poly_fit_2d(data, self.order, mask)
        elif self.ndims == 3:
            return self._poly_fit_3d(data, self.order, mask)
        else:
            raise ValueError('Only 2D and 3D data are supported')