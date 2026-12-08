# HMALayersTemperature.py
import numpy as np
from temperaturePreviousDay import temperaturePreviousDay

def HMALayersTemperature(timestamp, airTemp, humidity, windSpd, sunRad, ACPlacementTemp, 
                         ACPaveDepth, asphAbsorvipity, asphEmissivity, 
                         asphThermalConductivity, verbose):
    """
    PAVEMENT TEMPERATURE PROFILE MODULE FOR FLEXIBLE PAVEMENTS
    Calculate instant temperature profile throughout structure
    Use equations from the 1993 paper and LTPP Bells Equations to calculate temperature profile through the HMA layers.
    
    INPUT: 
    timestamp: array with time reference (1 unit is 1 day)
    airTemp: air temperature (deg. Celsius)
    humidity: relative air humidity (perc.)
    windSpd: wind speed (m/sec)
    sunRad: net solar radiation (Watt/m2)
    ACPlacementtemp: Temperature at which the last HMA layer has been placed (deg. C)
    ACPaveDepth: array containing the thickness of each HMA layer (cm)
    asphAbsorvipity: thermal absorvipity of the HMA layers (level 3 - single default value)
    asphEmissivity: thermal emissivity of the HMA layers (level 3 - single default value)
    asphThermalConductivity: thermal conductivity of the HMA layers (level 3 - single default value)
    verbose: boolean variable: 1 = report each calculation step on screen / 0 = run silently
    
    OUTPUT: asphLyrTemp = Matrix containing column of [HMA surf. temperature, avg temp in lyr1 ..... avg temp in lyr n]
    """
    
    # 1 - Initialize variables for the loop
    if verbose:
        print('    HMA temperature calculation:: initializing')
    
    n = len(timestamp)
    sigmaStephBoltz = 5.68e-8  # Stephan-Boltzmann constant [5.68 x 10-8 W/m2K4]
    asphLyrTemp = np.zeros((n, len(ACPaveDepth) + 1))  # Initialize asphLyr Temp
    depthTemp = 0.01 * ACPaveDepth[0]  # depth of the uppermost HMA layer - CONVERT FROM cm TO m
    
    # Assuming temperaturePreviousDay function is defined elsewhere
    tempPrevDay = temperaturePreviousDay(timestamp, airTemp)
    
    # Extract hours from timestamp (assuming timestamp is datetime objects)
    # In MATLAB: currentHour = datevec(timestamp); currentHour = currentHour(:,4)
    # In Python, we need to extract hour from datetime
    currentHour = np.array([t.hour for t in timestamp])
    
    zTemp = np.concatenate(([0], np.cumsum(ACPaveDepth)))  # array with depth - accumulated thickness
    
    # Pre-calculate values used in the equations
    qs = asphAbsorvipity * sunRad  # short-wave incoming radiation at any time
    pVapor = vaporPressure(airTemp, humidity)  # calculate actual vapor pressure [mmHg]
    emissivityAir = 0.77 - 0.28 * 10 ** (-0.074 * pVapor)
    qa = emissivityAir * sigmaStephBoltz * ((airTemp + 273.15) ** 4)  # long-wave radiation from atmosphere
    
    # 2 - Launch the loop: calculate temperature throughout the structure at time k
    for k in range(n):
        if verbose and k % 1000 == 0:
            print(f' \t HMA temperature completed {k/n*100:.2f} percent')
        
        # 1.1 - Solve Ts with a Newton-Raphson method
        tol = 0.03
        isTsSolved = False
        
        if k == 0:
            tempN = 1.5 * airTemp[0]
            tempD = 0.7 * airTemp[0]
        else:
            tempN = 0.5 * (asphLyrTemp[k-1, 0] + airTemp[k])
            tempD = asphLyrTemp[k-1, 1]
        
        while not isTsSolved:
            mean_temp = (tempN + 273.15 + airTemp[k] + 273.15) / 2
            hsTn = 698.24 * (0.00144 * (mean_temp ** 0.3) * (windSpd[k] ** 0.7) + 
                            0.00097 * (abs(tempN - airTemp[k]) ** 0.3))
            
            fTn = (qs[k] + qa[k] - asphEmissivity * sigmaStephBoltz * ((tempN + 273.15) ** 4) -
                   (-1) * asphThermalConductivity * (1/depthTemp) * (tempD - tempN) + 
                   (-1) * hsTn * (tempN - airTemp[k]))
            
            fPrimaTn = (-4 * asphEmissivity * sigmaStephBoltz * ((tempN + 273.15) ** 3) - 
                       asphThermalConductivity * (1/depthTemp) +
                       (-1) * hsTn * 1 + 
                       (-1) * (tempN - airTemp[k]) * 698.24 * 
                       (0.00144 * 0.3 * (mean_temp ** -0.3) * 0.5 * (windSpd[k] ** 0.7) + 
                       0.00097 * 0.3 * (abs(tempN - airTemp[k]) ** (-0.3))))
            
            if abs(fTn) < tol:
                isTsSolved = True
            else:
                tempN = tempN - fTn / fPrimaTn
        
        asphLyrTemp[k, 0] = tempN
        
        # 3 - Solve downward to the end of the asphalt layers using LTPP BELLS EQUATION
        ACTempAux = np.zeros(len(zTemp))
        ACTempAux[0] = tempN
        
        for j in range(1, len(zTemp)):
            # Apply the Bells equation throughout the AC layers
            # Note: zTemp MUST BE CONVERTED FROM CM TO MM
            term1 = -0.428 * airTemp[k] + 0.553 * tempPrevDay[k] + 2.63 * sin18(currentHour[k], 15.5)
            term2 = 0.027 * airTemp[k] * sin18(currentHour[k], 13.5)
            ACTempAux[j] = (2.78 + 0.912 * airTemp[k] + 
                          (np.log10(10 * zTemp[j]) - 1.25) * term1 + term2)
        
        # Average the boundary values to get the asphLyrTemp row
        ACAvgTempAux = np.zeros(len(zTemp) - 1)
        for j in range(len(ACAvgTempAux)):
            ACAvgTempAux[j] = np.mean([ACTempAux[j], ACTempAux[j+1]])
        
        asphLyrTemp[k, 1:] = ACAvgTempAux
    
    return asphLyrTemp
