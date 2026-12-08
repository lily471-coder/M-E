# calculateMR.py
import numpy as np

def calculateMR(materialID, moistureContent, MROpt, OptSaturation, OptMoisture):
    """
    GRANULAR LAYERS AND SUBGRADE UNSAT MR MODULE
    
    INPUT: 
    materialID: array stating for each granular layer its ID (to check if it's fine or coarse)
    MROpt: array stating for each granular layer and the sub-grade what is its MR in optimum compaction conditions [PSI by default]
    moistureContent: array containing the percent moisture content (by volume!!) of each granular layer and the MR
    OptSaturation: optimal saturation values
    OptMoisture: optimal moisture values
    
    OUTPUT: MRactual: array with the actual resilient Moduli for each layer, matching the actual moisture content
    
    METHODOLOGY: USE Witczak's formula (in 1-37A //app. DD; also mentioned by Bilodeau & Dore, 2011)
    
    ASSUMPTIONS:
    a) separate parameter values for fine [M and C families in SUCS] and coarse [S and G families] soils and base materials
    b) use default calibration values only (refer to 1-37A, appendix DD-1)
    """
    
    # 1 - set the equation's parameters for each material family
    p = np.zeros(len(MROpt))
    q = np.zeros(len(MROpt))
    b = np.zeros(len(MROpt))
    ks = np.zeros(len(MROpt))
    
    for i in range(len(materialID)):
        if materialID[i] > 150:
            # coarse materials (ID > 150)
            p[i] = -0.3123
            q[i] = 0.3
            ks[i] = 6.8157
        else:
            # fine materials (ID < 150)
            p[i] = -0.5934
            q[i] = 0.4
            ks[i] = 6.1324
        
        b[i] = np.log(-p[i] / q[i])  # NATURAL (e-based) logarithm
    
    # 2 - get saturation values for the materials' current moisture rate
    saturation = moistureContent * (OptSaturation / OptMoisture)
    
    # 3 - calculate the material's resilient modulus
    aux = 1 + np.exp(b + ks * (saturation - OptSaturation))
    logMRRatio = p + (q - p) / aux
    MRRatio = 10 ** logMRRatio
    MRactual = MROpt * MRRatio
    
    return MRactual
