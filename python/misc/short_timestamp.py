import numpy as np
from typing import Union, List
import datetime

def short_timestamp(long_time: Union[np.ndarray, List]) -> np.ndarray:
    """
    Auxiliary function to convert the hourly time series to a 6AM/6PM series
    
    Parameters:
    -----------
    long_time : array-like
        Array of datetime objects or timestamps
    
    Returns:
    --------
    short_time : np.ndarray
        Filtered array containing only 6AM and 6PM timestamps
    """
    
    # Convert to numpy array if not already
    if not isinstance(long_time, np.ndarray):
        long_time = np.array(long_time)
    
    # Check if we have datetime objects or timestamps
    if isinstance(long_time[0], datetime.datetime):
        # Extract hour from datetime objects
        hours = np.array([dt.hour for dt in long_time])
    else:
        # Assume we have datevec-style arrays or numeric timestamps
        # For simplicity, we assume the 4th element is hour (as in MATLAB datevec)
        try:
            hours = long_time[:, 4] if long_time.ndim > 1 else long_time
        except:
            # If that fails, assume it's a different format and try to extract
            # You might need to adjust this based on your actual data format
            hours = np.array([dt % 24 for dt in long_time])  # Simple modulo for demonstration
    
    # Locate those entries referring to any day at 6AM or 6PM
    interesting_pos = np.where((hours == 6) | (hours == 18))[0]
    short_time = long_time[interesting_pos]
    
    return short_time
