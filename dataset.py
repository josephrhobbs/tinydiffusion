# TinyDiffusion
# 
# Datasets

import numpy as np

class Dataset(object):
    """
    Dataset abstraction.
    """
    def __init__(self):
        """
        Initialize this dataset.
        """
        self.data = np.zeros((2, 1))

class SwissRoll(Dataset):
    """
    Swiss roll dataset.
    """
    def __init__(self, start, end, n):
        """
        Initialize a swiss roll.
        """
        super().__init__()
        theta = np.linspace(start, end, n)
        x = 0.5*theta*np.cos(theta)
        y = 0.5*theta*np.sin(theta)
        self.data = np.stack((x, y), axis=1)

class Datasaurus(Dataset):
    """
    Datasaurus data set.
    """
    def __init__(self, fpath):
        """
        Load this dataset.
        """
        super().__init__()
        self.data = 0.2*np.loadtxt(fpath, delimiter=',') - 10

