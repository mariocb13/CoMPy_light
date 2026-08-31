'''Module for numpy array additional functions.'''

import numpy as np

def split_axes(arr, axes):
    """
    The function takes a numpy array and a list of axes, and splits
    the array along each axis at all possible indices.  The function 
    returns a list of arrays, each array being a slice of the original
    array along the specified axes, at each possible index.

    Parameters:
    ----------

    arr : np.ndarray
        The input numpy array to be split.
    axes : List[int]
        A list of integers representing the axes along which the array should be split.
        
    Returns
    -------
    List[np.ndarray]
        A list of arrays, each array being a slice of the original array along
        the specified axes, at each possible index. You can use the join_list
        function to flatten the list. Otherwise, the list is a nested list of
        arrays, with the same number of nested lists as the number of axes.

    Example
    -------
    >>> x = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    >>> split_axes(x,[0])
    [array([[1, 2, 3]]), array([[4, 5, 6]]), array([[7, 8, 9]])]

    >>> split_axes(x,[1])
    [[array([[1]]), array([[2]]), array([[3]])], [array([[4]]), array([[5]]), array([[6]])], [array([[7]]), array([[8]]), array([[9]])]]
    """
    if type(axes) is not list:
        axes = [axes]
        
    if len(axes) == 0:
        return arr
    else:
        new_arr = np.array_split(arr, arr.shape[axes[0]], axis=axes[0])
        return [split_axes(a, axes[1:]) for a in new_arr]