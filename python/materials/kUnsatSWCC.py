# kUnsatSWCC.py
import numpy as np

def kUnsatSWCC(SWCCparameters, verbose):
    """
    Auxiliary function to calculate the hydraulic conductivity of the granular base layers
    using the SWCC (soil water char. curve)
    
    Inputs: SWCCparameters, which contain:
        - Saturated vol. water content 
        - Saturated hydr. conductivity of the granular layers (1st col)
        - SWCC parameters (refer to the MEPDG) (cols 2::2nd)
    Each row of SWCCparameters is one layer
    
    Outputs: a 3-D matrix (each "level" is for a single granular layer), which will contain 3 columns: 
        - the suction domain [0:1000 PSI converted to MPA] 
        - the corresponding vol. moisture content (calculated with the SWCC curve)
        - the hydraulic conductivity for that unsaturated conditions
    """
    
    waterWeight = 9800  # N/m3
    
    numLayers = SWCCparameters.shape[0]
    
    humSat = SWCCparameters[:, 0]  # saturated volumetric water content [%]
    kSat = SWCCparameters[:, 1]    # saturated-state hydraulic conductivity [m/sec]
    SWCCa = SWCCparameters[:, 2]   # parameter "a" for the SWCC curve [PSI]
    SWCCb = SWCCparameters[:, 3]   # parameter "b" for the SWCC curve [adim]
    SWCCc = SWCCparameters[:, 4]   # parameter "c" for the SWCC curve [adim]
    SWCChr = SWCCparameters[:, 5]  # parameter "hr" for the SWCC curve [PSI]
    
    hPSI = np.arange(0, 1010, 10)  # Domain for suction pressure MPA
    hPSI = hPSI.reshape(-1, 1)     # Make it a column vector
    m = len(hPSI)
    
    SWCC_matrix = np.zeros((m, 3, numLayers))
    
    # calculate the SWCC for each layer
    for k in range(numLayers):
        # calculate the C(h) parameter of the SWCC
        Ch_num = np.log(1 + 145.038 * hPSI / SWCChr[k])
        Ch_den = np.log(1 + 1000 * 145.038 / SWCChr[k])
        Ch = 1 - Ch_num / Ch_den
        
        # calculate the SWCC (vol. water content (suction))
        SWCC = (np.log(np.exp(1) + (hPSI / SWCCa[k]) ** SWCCb[k])) ** -SWCCc[k]
        SWCC = Ch * humSat[k] * SWCC  # volumetric moisture content for a given suction pressure
        
        SWCC_matrix[:, 0, k] = hPSI.flatten()
        SWCC_matrix[:, 1, k] = SWCC.flatten()
        
        # now calculate the unSat hydraulic conductivity
        suctionHead2 = hPSI ** 2
        kUnsat = np.ones((m, 1))
        
        for i in range(m-1, -1, -1):
            # first term of the summation [eqn 7 in F&Xi '94 (j = m)]
            auxNum = 1 / suctionHead2[m-1] * (2 * (m-1 - i) + 1)
            auxDen = 1 / suctionHead2[m-1] * (2 * (m-1) - 1)
            
            if i < m-1:  # don't run in the last iteration
                for j in range(m-2, i, -1):
                    auxNum += 1 / suctionHead2[j] * (1 + 2*j - 2*i)
                    auxDen += 1 / suctionHead2[j] * (-1 + 2*j)
            
            kUnsat[i] = kSat[k] * auxNum / auxDen
        
        SWCC_matrix[:, 2, k] = kUnsat.flatten()
    
    return SWCC_matrix
