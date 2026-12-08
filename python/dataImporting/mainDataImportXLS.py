import numpy as np
import openpyxl
from datetime import datetime
from matplotlib.dates import date2num


def import_pavement_data(dataImport_file):
    """
    Imports all pavement design data from an Excel workbook.

    Parameters
    ----------
    dataImport_file : str
        Path to the Excel file (e.g., 'dataImport.xlsx').

    Returns
    -------
    data : dict
        Contains all variables imported from the spreadsheet.
    """
    wb = openpyxl.load_workbook(dataImport_file, data_only=True)

    # Helper to read a single cell value (numeric or text)
    def get_cell(sheet, cell_ref):
        cell = wb[sheet][cell_ref]
        return cell.value

    # Helper to read a range of cells (e.g., 'B10:B11') as a numpy array (column vector)
    # ✅ 修复版：自动识别文本/数值，不会报错
    def get_range(sheet, range_str):
        from openpyxl.utils import range_boundaries
        min_col, min_row, max_col, max_row = range_boundaries(range_str)
        rows = []
        for row in wb[sheet].iter_rows(min_row=min_row, max_row=max_row,
                                       min_col=min_col, max_col=max_col,
                                       values_only=True):
            rows.append(row)

        # 安全转换：能转float就转，不能转（文本）保留原值
        safe_rows = []
        for row in rows:
            new_row = []
            for val in row:
                if val is None:
                    new_row.append(np.nan)
                else:
                    try:
                        new_row.append(float(val))
                    except:
                        new_row.append(val)  # 文本保留，不强制转float
            safe_rows.append(new_row)

        arr = np.array(safe_rows, dtype=object)

        # If single column, flatten to 1D
        if arr.shape[1] == 1:
            arr = arr.flatten()
        return arr

    # ------------------------------------------------------------------
    # --- PROBLEM SETTINGS READ ---
    # runVerbose from 'info'!B10:B11 (two cells)
    runVerbose_arr = get_range('info', 'B10:B11')
    runVerbose = bool(runVerbose_arr[0])  # first cell = verbose flag
    # exportToPDF = runVerbose_arr[1] (not used)

    # createFigures from 'info'!B14:B18 (five cells)
    createFigures = get_range('info', 'B14:B18')

    # saveDataName from 'info'!B21 (text)
    saveDataName = get_cell('info', 'B21')
    if saveDataName is None:
        saveDataName = ''
    saveDataName = str(saveDataName)

    # ------------------------------------------------------------------
    # --- PROJECT DATA IMPORT ---
    # 1 - Project location
    if runVerbose:
        print('dataImport:: importing Project"s general info')

    Loc = get_range('info', 'E10:E11')  # two rows
    locX = Loc[0]
    locY = Loc[1]

    startDate = get_range('info', 'H10:H12')  # year, month, day
    startYear, startMonth, startDay = int(startDate[0]), int(startDate[1]), int(startDate[2])
    # Fixed start at 18:00 (6 PM)
    startTimeStamp = date2num(datetime(startYear, startMonth, startDay, 18, 0, 0))

    designLife = get_cell('info', 'H16')

    # 2 - Trial pavement structure and subgrade
    if runVerbose:
        print('dataImport:: importing pavement trial structure info')

    getPaveSummary = get_range('pavStructure', 'M10:M14')
    paveCrossSlope = get_cell('pavStructure', 'D13')
    paveChipSeal = getPaveSummary[0]  # first cell
    paveLayersNumber = int(getPaveSummary[1])
    ACLayersNumber = int(getPaveSummary[2])
    totalDepth = getPaveSummary[3]
    ACtotalDepth = getPaveSummary[4]

    # Read pavement structure matrix (G10:J15)
    paveStructure = get_range('pavStructure', 'G10:J15')
    # paveStructure is a 2D numpy array (rows x columns)
    paveLevelInput = paveStructure[0, -1]  # first row, last column
    paveID = paveStructure[:, 0]  # column 1 (material IDs)
    paveDepths = paveStructure[:, 2]  # column 3 (depths)
    ACPaveDepth = paveStructure[:ACLayersNumber, 2]  # first ACLayersNumber rows, column 3

    # 3 - Site climate
    climateInputs = get_range('info', 'M11:M13')
    climateRandomSeed = climateInputs[2]
    climateLvl2ForceRecalc = climateInputs[1]
    climateLevel1 = climateInputs[0]

    # 5 - Distress thresholds (NCHRP 1-37A)
    readDistresses = get_range('info', 'R9:R10')
    maxRutDepth = readDistresses[0]
    maxIRI = readDistresses[1]
    maxCracking = get_range('info', 'R13:R16')  # four values

    initialDistress = get_range('info', 'W9:W10')
    initialRutDepth = initialDistress[0]
    initialIRI = initialDistress[1]

    # ------------------------------------------------------------------
    # Package everything into a dictionary
    data = {
        'runVerbose': runVerbose,
        'createFigures': createFigures,
        'saveDataName': saveDataName,
        'locX': locX,
        'locY': locY,
        'startTimeStamp': startTimeStamp,
        'designLife': designLife,
        'paveCrossSlope': paveCrossSlope,
        'paveChipSeal': paveChipSeal,
        'paveLayersNumber': paveLayersNumber,
        'ACLayersNumber': ACLayersNumber,
        'totalDepth': totalDepth,
        'ACtotalDepth': ACtotalDepth,
        'paveLevelInput': paveLevelInput,
        'paveID': paveID,
        'paveDepths': paveDepths,
        'ACPaveDepth': ACPaveDepth,
        'climateRandomSeed': climateRandomSeed,
        'climateLvl2ForceRecalc': climateLvl2ForceRecalc,
        'climateLevel1': climateLevel1,
        'maxRutDepth': maxRutDepth,
        'maxIRI': maxIRI,
        'maxCracking': maxCracking,
        'initialRutDepth': initialRutDepth,
        'initialIRI': initialIRI,
    }

    return data

# ----------------------------------------------------------------------
# Example usage:
# if __name__ == '__main__':
#     dataImport = 'dataImport.xlsx'
#     params = import_pavement_data(dataImport)
#     print(params['saveDataName'])