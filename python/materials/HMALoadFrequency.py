# HMALoadFrequency.py
import numpy as np

def HMALoadFrequency(HMALyrsDepth, axleSpeed, radiusAxle, HMAModulus, SubGradeMR):
    """
    Auxiliary function that calculates the time and (angular) frequency of load for the passage of a certain type of axle
    
    INPUT: 
    HMALyrsDepth: array containing the depths of each HMA layer [cm]
    axleSpeed: the speed at which the axle passes [km/h]
    radiusAxle: equivalent circular footprint radius for different weights of the referred axle type [cm]
    HMAModulus: vector of HMA elastic moduli [PSI]
    SubGradeMR: resilient modulus of the subgrade [PSI]
    
    OUTPUT: 
    timeLoad: matrix containing the time of load application (seconds) for each radiusAxle value on each HMA layer
    wLoad: vector containing the angular frequency for each timeload value
    """
    
    nHMAL = len(HMALyrsDepth)
    nAxles = len(radiusAxle)
    
    # 1 calculate timeLoad for each layer
    # Calculate "effective DEPTH" <Zeff> for each layer using Odemark methodology
    z = np.zeros(nHMAL)
    zeff = np.zeros(nHMAL)
    
    # moduliRatio (to compute zeff)
    moduliRatio = (HMAModulus / SubGradeMR) ** (1/3)
    
    # compute zeff for mid-layer positions
    zeff[0] = 0.5 * HMALyrsDepth[0] * moduliRatio[0]
    z[0] = 0.5 * HMALyrsDepth[0]
    
    for i in range(1, nHMAL):
        z[i] = 0.5 * HMALyrsDepth[i] + np.sum(HMALyrsDepth[:i])
        zeff[i] = 0.5 * HMALyrsDepth[i] * moduliRatio[i] + np.sum(HMALyrsDepth[:i] * moduliRatio[:i])
    
    # calculate "effective length" <leff> for each layer
    leff = np.zeros((nHMAL, nAxles))
    
    for j in range(nAxles):
        leff[:, j] = 2 * (radiusAxle[j] + zeff)
    
    # Calculate the time of passage (convert leff to inches and axleSpeed to mph)
    # leff is in cm, convert to inches: divide by 2.54
    # axleSpeed is in km/h, convert to mph: divide by 1.60934
    timeLoad = (leff / 2.54) / (17.6 * axleSpeed / 1.60934)
    
    # 2 finally calculate wLoad
    wLoad = 1 / timeLoad
    
    # add the correction factors suggested by AlQadi et al (2008)
    CorrFactor = 0.03 * z + 0.2333
    
    for j in range(nAxles):
        wLoad[:, j] = CorrFactor * wLoad[:, j]
    
    return timeLoad, wLoad
