# temperaturePreviousDay.py
import numpy as np

def temperaturePreviousDay(hourlyTimestamp, tempRecord):
    """
    Calculate the average temperature for the day before hourly timestamp(s)
    
    INPUT:
    hourlyTimestamp: hourly timeStamp array
    tempRecord: temperature record array
    
    OUTPUT:
    t = array with average temperature of the previous day for each timestamp
    """
    
    hourlyTimestamp = np.floor(hourlyTimestamp)  # round down to day value
    t = np.zeros_like(hourlyTimestamp)
    
    # 1 - solve t for the first day
    locateDay1 = np.where(hourlyTimestamp == hourlyTimestamp[0])[0]
    t[locateDay1] = np.mean(tempRecord[locateDay1])
    
    # 1.2 - solve for day 2: fill 24 positions with avg. from day 1 as well
    if len(hourlyTimestamp) > 1:
        locateDay2 = np.where(hourlyTimestamp == hourlyTimestamp[0] + 1)[0]
        if len(locateDay2) > 0:
            t[locateDay2] = np.mean(tempRecord[locateDay1])
    
    # 2 - solve t for day 3 onward: t(day i) = tempRecord (day i-1)
    if len(hourlyTimestamp) > 2 and len(locateDay2) > 0:
        for k in range(locateDay2[-1] + 1, len(hourlyTimestamp)):
            dayK = np.where(hourlyTimestamp == hourlyTimestamp[k] - 1)[0]
            
            if len(dayK) == 0:
                # missing 29th Feb problem - check from the 1st of march to the 28th of feb
                dayK = np.where(hourlyTimestamp == hourlyTimestamp[k] - 2)[0]
            
            if len(dayK) > 0:
                t[k] = np.mean(tempRecord[dayK])
    
    return t
