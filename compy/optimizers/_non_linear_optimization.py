import numpy as np
from scipy.optimize import minimize, minimize_scalar, differential_evolution
from scipy.optimize._minimize import MINIMIZE_METHODS, MINIMIZE_SCALAR_METHODS 

ADDITIONAL_METHODS = ['differential_evolution']

def minimizer(fun, x0=None, args=(), method=None, bracket=None, jac=None, hess=None,
             hessp=None, bounds=None, constraints=(), tol=None,
             callback=None, options=None, **kwargs):
    '''Wrapper to unify scipy.optimize minimize and global minimization functions'''

    if method is None:
        method = 'L-BFGS-B'

    if method in MINIMIZE_METHODS:
        res = minimize(fun, x0, args, method, jac, hess, hessp,
                       bounds, constraints, tol, callback, options)
    elif method in MINIMIZE_SCALAR_METHODS:
        res = minimize_scalar(fun, bracket, bounds, args,
                    method, tol, options)
    elif method in ADDITIONAL_METHODS:
        if method == 'differential_evolution':
            res = differential_evolution(
                fun, bounds, args = args, x0 = x0, constraints = constraints, callback = callback, **kwargs)
    else:
        raise ValueError('Unknown optimization method: %s' % method)
    return res