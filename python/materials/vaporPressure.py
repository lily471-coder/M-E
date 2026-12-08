# vaporPressure.py
import numpy as np
import os

def vaporPressure(temp, hum):
    """
    Calculate the actual vapor pressure for a site at temperature and humidity
    
    INPUT:
    temp: temperature [in C]
    hum: humidity value [percentage]
    
    OUTPUT:
    pvap: actual vapor pressure [mmHg]
    """
    
    # Load vapor pressure table
    # Assuming the vapor pressure table is available as a CSV file
    pvap_table_path = './dataFiles/pvapTable.csv'
    
    if not os.path.exists(pvap_table_path):
        # Create a simple vapor pressure table if file doesn't exist
        # This is a simplified version - in practice, you should use a complete table
        temp_range = np.arange(-20, 51, 1)
        pvap_max = 4.58 * np.exp(17.27 * temp_range / (temp_range + 237.3))  # Tetens formula
        pvapTable = np.column_stack([temp_range, pvap_max])
    else:
        pvapTable = np.loadtxt(pvap_table_path, delimiter=',')
    
    # Interpolate maximum vapor pressure for given temperature
    pvapMaxima = np.interp(temp, pvapTable[:, 0], pvapTable[:, 1])
    
    # Compute the actual vapor pressure
    pvap = hum / 100 * pvapMaxima
    
    return pvap
