import re
import numpy as np
import pandas as pd
from datetime import datetime
from matplotlib.dates import date2num
from openpyxl.utils import column_index_from_string

def climateLoadLocalXLS(srcSpreadsheet, verbose=False):
    """
    Load a Level 1 climate record from an Excel spreadsheet.
    This function mimics MATLAB's climateLoadLocalXLS.

    Parameters
    ----------
    srcSpreadsheet : str
        Path or name of the Excel file to read.
    verbose : bool, optional
        If True, prints status messages.

    Returns
    -------
    climateRecord : np.ndarray, shape (n_rows, 6)
        Array where:
        - column 0 : MATLAB datenum (days since 0001‑01‑01)
        - columns 1‑5 : the next five numeric columns from the spreadsheet
    """
    if verbose:
        print('Climate records import starting....')

    # 1. Confirm / change filename
    print(f"Please confirm the name of the spreadsheet to import from... (1 = yes, currently {srcSpreadsheet})")
    answer = input().strip()
    if answer.lower() not in ('1', 'yes', 'y'):
        srcSpreadsheet = input('Please give the name of the spreadsheet (in quotes): ').strip()

    # 2. Confirm / change sheet name (default = 'climate')
    defaultSheet = 'climate'
    print(f"Please confirm the name of the sheet to read from... (1 = yes, currently {defaultSheet})")
    answer = input().strip()
    if answer.lower() not in ('1', 'yes', 'y'):
        sheetName = input('Please give the name of the sheet (in quotes): ').strip()
    else:
        sheetName = defaultSheet

    # 3. Ask for the Excel range (e.g., 'A5:J73484')
    importRange = input('Please type in the range to import from (in quotes): ').strip()

    # 4. Parse the range string
    def _parse_excel_range(range_str):
        """Convert Excel range like 'A5:J73484' to (min_row, max_row, min_col, max_col)."""
        match = re.match(r'([A-Z]+)(\d+):([A-Z]+)(\d+)', range_str)
        if not match:
            raise ValueError(f"Invalid range format: {range_str}")
        start_col_str, start_row_str, end_col_str, end_row_str = match.groups()
        min_row = int(start_row_str)
        max_row = int(end_row_str)
        min_col = column_index_from_string(start_col_str)
        max_col = column_index_from_string(end_col_str)
        return min_row, max_row, min_col, max_col

    min_row, max_row, min_col, max_col = _parse_excel_range(importRange)

    # 5. Read the specified range using pandas (numeric data only)
    #    skip rows before min_row, use only the required columns.
    skiprows = min_row - 1
    nrows = max_row - min_row + 1
    usecols = list(range(min_col - 1, max_col))   # convert to 0‑based indices

    df = pd.read_excel(srcSpreadsheet, sheet_name=sheetName,
                       header=None, skiprows=skiprows, nrows=nrows,
                       usecols=usecols, dtype=float)

    # Convert to numpy array; any non‑numeric cells become NaN
    data = df.values

    if data.shape[1] < 9:   # need at least 4 time columns + 5 data columns
        raise ValueError("Spreadsheet must contain at least 9 columns (month, day, year, hour + 5 data columns)")

    # Columns as per MATLAB indexing: month, day, year, hour, then data
    month = data[:, 0].astype(int)
    day   = data[:, 1].astype(int)
    year  = data[:, 2].astype(int)
    hour  = data[:, 3].astype(int)
    data_cols = data[:, 4:]          # all remaining columns

    if data_cols.shape[1] < 5:
        raise ValueError("At least 5 numeric data columns are required after the time columns")

    # 6. Build MATLAB‑compatible datenum timestamps
    dates = [datetime(y, m, d, h, 0, 0)
             for y, m, d, h in zip(year, month, day, hour)]
    timestamps = date2num(dates)     # column vector, shape (n_rows,)

    # 7. Assemble output array: timestamp + first five data columns
    n_rows = data.shape[0]
    climateRecord = np.zeros((n_rows, 6), dtype=float)
    climateRecord[:, 0] = timestamps
    climateRecord[:, 1:6] = data_cols[:, :5]   # take first 5 data columns

    return climateRecord