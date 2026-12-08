import numpy as np
from typing import List, Tuple, Union

def avg_down(long_temp: np.ndarray, long_timestamp: np.ndarray, short_timestamp: np.ndarray) -> np.ndarray:
    """
    This auxiliary function will convert the hourly temperature record stored
    in long_temp (length matching long_timestamp) and calculate the average.
    
    Assuming all timestamp input vectors are column vectors; long_temp is a
    matrix, code will perform the averaging over columns
    Averages will be reported at 6AM and 6PM.
    
    Parameters:
    -----------
    long_temp : np.ndarray
        Temperature matrix with shape (n_timestamps, n_columns)
    long_timestamp : np.ndarray
        Long timestamp vector
    short_timestamp : np.ndarray
        Short timestamp vector (6AM/6PM)
    
    Returns:
    --------
    temp_short : np.ndarray
        Averaged temperature matrix with shape (len(short_timestamp), n_columns)
    """
    
    nst = len(short_timestamp)
    rows, cols = long_temp.shape
    temp_short = np.zeros((nst, cols))
    
    # Scan the short timestamp vector, locate when each short timestamp occurs
    # in the long vector, and average the temperature
    for i in range(nst):
        # Find position in long_timestamp
        pos = np.where(long_timestamp == short_timestamp[i])[0]
        if len(pos) > 0:
            pos = pos[0]  # Take the first match
            
            # Pick the temperature records in the long_temp series from which
            # you need the average value
            if pos <= 11:
                aux_vec = long_temp[0:pos + 1, :]  # Python slicing is exclusive at end
            else:
                aux_vec = long_temp[pos - 11:pos + 1, :]
            
            # Calculate mean and store in output
            temp_short[i, :] = np.mean(aux_vec, axis=0)  # Perform the mean for each column
    
    return temp_short
