# materialsParametersLvl2.py
"""
PAVEMENT PROPERTIES IMPORTER

This script imports materials properties from library for Level 2 analysis
"""
import numpy as np
import pandas as pd

def materialsParametersLvl2(dataImport, paveID, runVerbose, isThisOctave):
    """
    Import materials' properties from library for Level 2 analysis

    INPUT:
    dataImport: path to Excel file containing materials catalog
    paveID: array of pavement layer IDs
    runVerbose: boolean for verbose output
    isThisOctave: boolean indicating if running in Octave environment (not used in Python)

    OUTPUT: Various material parameters for HMA, granular materials, and soils
    """

    if runVerbose:
        print("importing materials' properties from library")

    # Read HMA materials library
    HMALibrary = pd.read_excel(dataImport, sheet_name='materialsCatalog',
                               usecols='B:L', skiprows=9, nrows=25)

    # Read granular materials library
    granularLibrary = pd.read_excel(dataImport, sheet_name='materialsCatalog',
                                   usecols='B:AA', skiprows=38, nrows=51)

    # ASPHALT CONCRETE MATERIALS' PROPERTIES
    asphAbsorvipity = 0.93
    asphEmissivity = 0.93
    asphThermalConductivity = 1.0811
    ACPlacementTemp = 160  # deg. C
    asphCrackInfiltrationRate = 0.10

    # Retrieve HMA layer IDs (all layer IDs lower than 100 are HMA layers)
    HMA_ID = [id for id in paveID if id < 100]

    # Get rows corresponding to HMA_ID from HMALibrary
    HMARowsToPick = []
    for hma_id in HMA_ID:
        row = HMALibrary[HMALibrary.iloc[:, 0] == hma_id]
        if not row.empty:
            HMARowsToPick.append(row.index[0])

    # Extract parameters (columns: 5, 7, 8, 9 in MATLAB; in Python, 0-based: 4, 6, 7, 8)
    HMAP200 = HMALibrary.iloc[HMARowsToPick, 6].values  # Column 7 in MATLAB
    HMAVa = HMALibrary.iloc[HMARowsToPick, 8].values    # Column 9 in MATLAB
    HMAVb = HMALibrary.iloc[HMARowsToPick, 9].values    # Column 10 in MATLAB
    HMAP25c = HMALibrary.iloc[HMARowsToPick, 10].values # Column 11 in MATLAB

    HMAparameters = np.column_stack([HMAP200, HMAVa, HMAVb, HMAP25c])

    # GRANULAR MATERIALS AND SOILS' PROPERTIES
    gran_ID = [id for id in paveID if 100 < id < 200]

    granRowsToPick = []
    for gran_id in gran_ID:
        row = granularLibrary[granularLibrary.iloc[:, 0] == gran_id]
        if not row.empty:
            granRowsToPick.append(row.index[0])

    # Extract parameters
    granP200 = granularLibrary.iloc[granRowsToPick, 4].values    # Column 5 in MATLAB
    granPI = granularLibrary.iloc[granRowsToPick, 7].values      # Column 8 in MATLAB
    granMR = granularLibrary.iloc[granRowsToPick, 9].values      # Column 10 in MATLAB
    granPoiss = granularLibrary.iloc[granRowsToPick, 10].values  # Column 11 in MATLAB
    granDens = granularLibrary.iloc[granRowsToPick, 13].values   # Column 14 in MATLAB
    granPerc = granularLibrary.iloc[granRowsToPick, 15].values   # Column 16 in MATLAB
    granHumidity = granularLibrary.iloc[granRowsToPick, 17:20].values  # Columns 18:20 in MATLAB
    granKHidr = granularLibrary.iloc[granRowsToPick, 21].values  # Column 22 in MATLAB
    granSWCC = granularLibrary.iloc[granRowsToPick, 22:26].values  # Columns 23:26 in MATLAB

    granSWCCParameters = np.column_stack([granHumidity[:, -1], granKHidr, granSWCC])
    granularParameters = np.column_stack([granMR, granPoiss, granDens, granPerc])

    # Return all parameters as a dictionary
    return {
        'asphAbsorvipity': asphAbsorvipity,
        'asphEmissivity': asphEmissivity,
        'asphThermalConductivity': asphThermalConductivity,
        'ACPlacementTemp': ACPlacementTemp,
        'asphCrackInfiltrationRate': asphCrackInfiltrationRate,
        'HMAparameters': HMAparameters,
        'granularParameters': granularParameters,
        'granSWCCParameters': granSWCCParameters
    }
