import numpy as np
from typing import List, Dict, Any
import datetime

def prod_one_post_processing(output_points: List[int], short_timestamp: np.ndarray, 
                            pave_depths: np.ndarray = None) -> Dict[str, List[Dict]]:
    """
    Product-One M-E output review script
    
    This script creates a dictionary structure with a subset of all the output data
    from a Prod-One run.
    
    Parameters:
    -----------
    output_points : List[int]
        List of indices for which timestamps you want outputs
    short_timestamp : np.ndarray
        Array of short timestamps (6AM/6PM)
    pave_depths : np.ndarray, optional
        Pavement depths
    
    Returns:
    --------
    output_dict : Dict
        Dictionary containing three structures:
        - base_props: Base properties
        - stress_strain: Stress and strain values
        - distress_values: Distress values
    """
    
    print("Product-One M-E output review script.....")
    
    # TODO: Add check for variables of the Prod-One workspace
    # IF NONE, ASK THE USER TO OPEN A MAT FILE WITH A RUN RESULT!
    
    # Parse output_points to a column (numpy array) just in case
    output_points = np.array(output_points).flatten()
    n = len(output_points)
    
    # Get output dates
    # Assuming short_timestamp contains datetime objects
    output_date = []
    for point in output_points:
        if point < len(short_timestamp):
            if isinstance(short_timestamp[point], datetime.datetime):
                dt = short_timestamp[point]
                output_date.append([dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second])
            else:
                # Handle numeric timestamps
                output_date.append([0, 0, 0, 0, 0, 0])  # Placeholder
    
    # Initialize structures
    output_base_props = []
    output_stress_strain = []
    output_distress_values = []
    
    # Fill up the structures as needed
    for i in range(n):
        point_idx = output_points[i]
        
        # Base properties
        base_prop = {
            'point': point_idx,
            'date': output_date[i] if i < len(output_date) else [0, 0, 0, 0, 0, 0],
            'pav_thicknesses': pave_depths.copy() if pave_depths is not None else None,
            'asphaltE': None,  # Placeholder - these should be filled with actual data
            'asphaltv': None,
            'granMR': None,
            'granv': None
        }
        output_base_props.append(base_prop)
        
        # Stress strain
        stress_strain = {
            'point': point_idx,
            'date': output_date[i] if i < len(output_date) else [0, 0, 0, 0, 0, 0],
            'stressX': None,
            'strainX': None,
            'stressY': None,
            'strainY': None,
            'stressZ': None,
            'strainZ': None,
            'strainH': None,
            'strainPlastic': None
        }
        output_stress_strain.append(stress_strain)
        
        # Distress values
        distress = {
            'point': point_idx,
            'date': output_date[i] if i < len(output_date) else [0, 0, 0, 0, 0, 0],
            'alligatorDamage': None,
            'topDownDamage': None,
            'rutDepthIncr': None,
            'rutDepthTotal': None,
            'IRI': None,
            'PSI': None
        }
        output_distress_values.append(distress)
    
    return {
        'base_props': output_base_props,
        'stress_strain': output_stress_strain,
        'distress_values': output_distress_values
    }
