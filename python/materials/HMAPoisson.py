# HMAPoisson.py
import numpy as np

def HMAPoisson(Edyn, inputLevel, verbose):
    """
    Auxiliary function that will calculate the HMA mix poisson ratio according to level of input
    
    INPUT: 
    EDyn: 3-D array containing the dynamic modulus E* of all the HMA layers under different load freqs. over time
    inputLevel: level of input (1, 2, or 3)
    verbose: boolean variable
    
    OUTPUT: 
    nu = 3D array matrix with the Poisson coefficient for each HMA layer
    """
    
    if inputLevel not in [1, 2, 3]:
        raise ValueError('HMA Poisson coefficient calculator error:: Level of input not supported')
    
    # For interim version, all input levels use the same calculation
    nu = 0.15 + 0.35 / (1 + np.exp(-1.63 + 3.84e-6 * Edyn))
    
    return nu
