# HMAModulus.py
import numpy as np

def HMAModulus(HMAtemperature, HMAparameters, HMAFrequency, inputLevel, verbose):
    """
    Auxiliary function that will calculate the HMA mix dynamic modulus off mix or binder properties
    
    INPUT: 
    HMAtemperature: array containing the predicted temperature series of each HMA layer during the design period [in C]
    HMAparameters: matrix containing, for each HMA layer: P200, Va, Vb, P25c
    HMAFrequency: load frequency values
    inputLevel: level of input (1, 2, or 3)
    verbose: boolean variable (1 = report on screen progress of calculations / 0 = run silently)
    
    OUTPUT: 
    E = 3D array matrix with the E* value for each temperature (timestamp) value [PSI]
    """
    
    if inputLevel not in [1, 2, 3]:
        raise ValueError('HMA Master Curve Calculator error:: Level of input not supported')
    
    # For interim version, all input levels use the same calculation
    # WARNING: HMATemperature matrix has the temperature of each layer PLUS the temperature at the surface
    HMAtemperature = HMAtemperature[:, 1:]  # Peel off 1st column
    
    nTemp, nHMA = HMAtemperature.shape
    nFreqs = len(HMAFrequency)
    E = -1 * np.ones((nHMA, nFreqs, nTemp))
    
    P200 = HMAparameters[:, 0]
    Va = HMAparameters[:, 1]
    Vb = HMAparameters[:, 2]
    P25c = HMAparameters[:, 3]
    
    for k in range(nTemp):
        if verbose and k % 1000 == 0:
            print(f' \t HMA E* calculation completed {k/nTemp*100:.2f} percent')
        
        # solve E* with the Asphalt Institute (1979) equations for each temperature
        lambda_val = 29508.2 * (P25c ** -2.1929) * np.ones((nHMA, nFreqs))
        tempF = HMAtemperature[k, :] * 1.8 + 32  # Convert from deg. C to F
        
        # Create matrices of appropriate size
        tempK = np.tile(tempF[:, np.newaxis], (1, nFreqs))
        beta5 = 1.3 + 0.49825 * np.log10(HMAFrequency)
        beta5 = np.tile(beta5, (nHMA, 1))
        beta4 = 0.483 * np.tile(Vb[:, np.newaxis], (1, nFreqs))
        
        # Calculate beta3
        P200_tiled = np.tile(P200[:, np.newaxis], (1, nFreqs))
        Va_tiled = np.tile(Va[:, np.newaxis], (1, nFreqs))
        lambda_tiled = np.tile(lambda_val[:, 0][:, np.newaxis], (1, nFreqs))
        
        beta3 = (0.533833 + 0.028829 * (P200_tiled * (HMAFrequency ** -0.1703)) - 
                 0.03476 * Va_tiled + 0.070377 * lambda_tiled + 
                 0.931757 * (HMAFrequency ** -0.02774))
        
        beta2 = np.sqrt(beta4) * (tempK ** beta5)
        beta1 = beta3 + 0.000005 * beta2 - 0.00189 * beta2 * (HMAFrequency ** -1.1)
        E[:, :, k] = 100000 * (10 ** beta1)  # Modulus in PSI!
    
    return E
