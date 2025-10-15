# TinyDiffusion
# 
# Ideal Denoiser Implementation

import numpy as np

class Denoiser(object):
    """
    Denoiser model.
    """
    def __init__(self):
        """
        Initialize a generic denoiser.
        """
        pass

class IdealDenoiser(Denoiser):
    """
    Ideal denoiser, given a dataset.
    """
    def __init__(self, dataset):
        """
        Initialize this denoiser.
        """
        super().__init__()
        self.dataset = dataset

    def __call__(self, x, sigma):
        """
        Given a noised sample `x` and a noise level
        `sigma`, predict the amount of noise added to
        this sample.
        """
        exponent = -1/2/pow(sigma, 2) * np.power(np.linalg.norm(x - self.dataset.data, axis=1), 2)

        # Required for numerical stability
        c = np.max(exponent)
        exponent -= c
        exponent = exponent.reshape(-1, 1)
        
        return 1/sigma * (x - np.sum(self.dataset.data * np.exp(exponent), axis=0) / np.sum(np.exp(exponent), axis=0))
