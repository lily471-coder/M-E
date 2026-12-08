# sin18.py
import numpy as np

def sin18(x, z):
    """
    Calculate the sin of the current hour in the 18-hour cycle, as defined for the BELLS equations
    
    INPUT: 
    x = hour in decimal time
    z = an auxiliary hour (the BELLS equations use 15.5 and 13.5 in different terms)
    
    OUTPUT: 
    y = value for sin18(x)
    """
    
    # Manage the hours following the RD-98-085 rule
    if z == 15.5:
        if 0 <= x <= 5:
            x = x + 24  # for hours between 0:00 and 5:00, sum 24 hours
        elif 5 < x < 11:
            x = 11  # for hours between 5:00 and 11:00, replace for 11:00
    elif z == 13.5:
        if 0 <= x <= 3:
            x = x + 24  # for hours between 0:00 and 3:00, sum 24 hours
        elif 3 < x < 9:
            x = 9  # for hours between 3:00 and 9:00, replace for 9:00
    
    # Calculate the sin of the hour x
    angle = 2 * np.pi * (x - z) / 18
    y = np.sin(angle)
    
    return y
