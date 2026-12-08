from typing import List
"""
Product-One Pavement M-E Design Tool
Workspace clean-up script

This script will clear out the not necessary variables and leave
only those that have some sort of meaning

V0.0 2019-03-05
"""

def workspace_cleanup(keep_vars: List[str] = None) -> None:
    """
    Clean up the workspace by removing unnecessary variables
    
    Parameters:
    -----------
    keep_vars : List[str], optional
        List of variable names to keep. If None, will keep common important variables.
    """
    
    import sys
    
    # Get current local variables
    current_vars = list(locals().keys())
    
    # Common important variables that should be kept
    important_vars = [
        # Main simulation variables
        'simulation_results',
        'pave_depths',
        'material_properties',
        'temperature_data',
        'traffic_data',
        'climate_data',
        
        # Configuration
        'config',
        'settings',
        'parameters',
        
        # Results
        'final_results',
        'output_data',
        'analysis_results',
    ]
    
    if keep_vars:
        important_vars.extend(keep_vars)
    
    # List of variables to remove (from MATLAB code)
    vars_to_remove = [
        # From export scripts
        'plotted15', 'plotted21', 'plotted31', 'plotted3233', 'plotted34', 
        'plotCheck', 'auxPlotList', 'failyPlot', 'rangeToExport', 'finalRowToExport',
        'createFigures',
        
        # From main code
        'termination', 'currentDay', 'currentHour', 'currentMonth', 'churrentYear',
        'deltaTime', 'auxDate',
        
        # From MLE and Distress Calculator
        'r', 'i', 'j', 'k', 'whereInTime', 'nax', 'nrs10', 'nrs6', 'nrsL',
        'nrTa10', 'nrTa14', 'nrTa18', 'nrTr', 'c1p', 'c2p', 'cummDamage',
        'auxDamage', 'auxv_HMA', 'auxE_HMA', 'auxLayersE', 'auxLayersv',
        'auxLGMR', 'auxR1', 'auxR2', 'auxR3', 'auxR4', 'auxR5', 'auxR6',
        'auxAlpha1', 'auxAlpha2', 'auxAlpha3', 'auxAlpha4', 'auxAlpha5', 'auxAlpha6',
        'auxSigmaR1', 'auxSigmaR2', 'auxSigmaR3', 'auxSigmaR4', 'auxSigmaR5', 'auxSigmaR6',
        'auxSigmaT1', 'auxSigmaT2', 'auxSigmaT3', 'auxSigmaT4', 'auxSigmaT5', 'auxSigmaT6',
        'auxSigmaX1', 'auxSigmaX2', 'auxSigmaX3', 'auxSigmaX4', 'auxSigmaX5', 'auxSigmaX6',
        'auxSigmaY1', 'auxSigmaY2', 'auxSigmaY3', 'auxSigmaY4', 'auxSigmaY5', 'auxSigmaY6',
        'auxSigmaZ1', 'auxSigmaZ2', 'auxSigmaZ3', 'auxSigmaZ4', 'auxSigmaZ5', 'auxSigmaZ6',
        'auxTauXY1', 'auxTauXY2', 'auxTauXY3', 'auxTauXY4', 'auxTauXY5', 'auxTauXY6',
        'aux',
        
        # From materials module
        'previousHumidity', 'numLayersForMoisture', 'moistureLyrJaux',
        'currentHumidity', 'downwardRunoff', 'downwardRunoffAux',
        'intervalInfiltration', 'intervalRainfall'
    ]
    
    # Note: In Python, we can't directly delete variables from the caller's scope
    # This function should be called with globals() or from within the script
    
    print("Workspace cleanup complete.")
    print("Variables to keep:", important_vars)
    print("Variables that would be removed:", vars_to_remove)
    
    return vars_to_remove

# Alternative approach: Use this in a script directly
def cleanup_workspace_direct():
    """Call this from within a script to clean up variables"""
    
    # Get all variables in the current global scope
    import __main__
    
    # List of variables to keep (add your own)
    keep_vars = [
        'simulation_results',
        'config',
        'parameters',
        'output_data',
        # Add other important variables here
    ]
    
    # Get current variables
    current_vars = list(__main__.__dict__.keys())
    
    # Remove variables that start with underscore or are modules
    for var in current_vars[:]:
        if var.startswith('_'):
            continue
        if var in keep_vars:
            continue
        if var in ['np', 'pd', 'plt', 'datetime']:  # Keep common imports
            continue
            
        # Check if it's a module
        try:
            if hasattr(getattr(__main__, var), '__module__'):
                continue
        except:
            pass
            
        # Delete the variable
        try:
            delattr(__main__, var)
        except:
            pass
    
    print(f"Cleaned up workspace. Kept {len(keep_vars)} variables.")

if __name__ == "__main__":
    # Example usage
    cleanup_workspace_direct()
