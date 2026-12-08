import numpy as np
import openpyxl
from openpyxl.utils import get_column_letter
from datetime import datetime

def export_simulation_results(
    filename,
    saveDataName,
    longTimestamp,      # MATLAB datenum vector (N,)
    airTemp,            # (N,)
    humidity,           # (N,)
    windSpd,            # (N,)
    rainFall,           # (N,)
    sunRad,             # (N,)
    designAADT,         # matrix: first row years, rows 2:end AADT per vehicle class (shape (n_classes+1, n_years))
    simpleTrafficReport,# (n_years, n_categories)  # or transposed? original uses simpleTrafficReport' (so transposed)
    asphLyrTemp,        # (N, n_layers)  surface and HMA layers temperatures
    shortTimestamp,     # shorter timestamps for infiltration/distress (e.g., daily)
    shortRainfall,      # (M,)
    surfaceInfiltration,# (M,)
    surfaceRunoff,      # (M,)
    layersMoisture,     # (M, n_layers_moisture)
    MR,                 # resilient modulus (M, n_layers_mr)  # original wrote i9:m so maybe 5 columns? adapt as needed
    rutDepth,           # (M, n_rut_columns)  original uses rutDepth(:,end)
    topDownCrack,       # (M,1)
    alligatorCrack,     # (M,1)
    IRI,                # (M,1)
    PSI,                # (M,1)
    termination,        # length of shorter series (M)
    runVerbose=True
):
    """
    Export all simulation results to an Excel workbook.
    Replicates the MATLAB script's xlswrite calls.
    """
    if runVerbose:
        print("Spreadsheet Export:: Exporting simulated climate variables")

    # ------------------------------------------------------------------
    # Helper: convert array of [year,month,day,hour] (auxDate) to list of lists
    # In the original, auxDate = datevec(longTimestamp) -> Nx6 matrix.
    # Here we assume you already have the datevec as a numpy array (N,6) or (N,4)
    # We'll compute it from longTimestamp (MATLAB datenum) using matplotlib.dates.num2date?
    # But easier: the caller can provide auxDate directly. We'll keep it simple:
    # Expect that auxDate is already calculated and passed as an extra argument.
    # However, in the original script, they compute auxDate = datevec(longTimestamp)
    # and then later clear it. We'll replicate that: compute auxDate inside if not given.
    # For simplicity, we'll compute auxDate from longTimestamp using a conversion function.
    from matplotlib.dates import num2date
    auxDate = np.array([
        [d.year, d.month, d.day, d.hour, d.minute, d.second]
        for d in num2date(longTimestamp)
    ])
    # but we only need first 4 columns (year, month, day, hour)
    auxDate = auxDate[:, :4].astype(int)

    # --- Sheet: climate ---
    wb = openpyxl.Workbook()
    # Remove default sheet if needed; we'll create all sheets explicitly
    default_sheet = wb.active
    wb.remove(default_sheet)

    # Create climate sheet
    ws_climate = wb.create_sheet("climate")
    # Write tag at G2, G3
    ws_climate['G2'] = saveDataName
    ws_climate['G3'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")  # datestr(now,23) -> 'yyyy-mm-dd HH:MM:SS'
    # Write timestamp columns (year,month,day,hour) from row 9
    start_row = 9
    end_row = start_row + len(longTimestamp) - 1
    for i, (yr, mo, dy, hr) in enumerate(auxDate):
        row = start_row + i
        ws_climate.cell(row=row, column=1, value=yr)
        ws_climate.cell(row=row, column=2, value=mo)
        ws_climate.cell(row=row, column=3, value=dy)
        ws_climate.cell(row=row, column=4, value=hr)
    # Write airTemp to column E (5)
    for i, val in enumerate(airTemp):
        ws_climate.cell(row=start_row + i, column=5, value=float(val))
    # Write humidity to column F (6)
    for i, val in enumerate(humidity):
        ws_climate.cell(row=start_row + i, column=6, value=float(val))
    # Write windSpd to column G (7)
    for i, val in enumerate(windSpd):
        ws_climate.cell(row=start_row + i, column=7, value=float(val))
    # Write rainFall to column H (8)
    for i, val in enumerate(rainFall):
        ws_climate.cell(row=start_row + i, column=8, value=float(val))
    # Write sunRad to column I (9)
    for i, val in enumerate(sunRad):
        ws_climate.cell(row=start_row + i, column=9, value=float(val))

    # ------------------------------------------------------------------
    # Sheet: traffic
    if runVerbose:
        print("Spreadsheet Export:: Exporting traffic prediction results")
    ws_traffic = wb.create_sheet("traffic")
    # designAADT: first row = years; rows 2:end = AADT per vehicle class
    # original writes designAADT(1,:)' to B9:B... -> column B, years
    years = designAADT[0, :]  # shape (n_years,)
    n_years = len(years)
    start_row = 9
    end_row = start_row + n_years - 1
    for i, yr in enumerate(years):
        ws_traffic.cell(row=start_row + i, column=2, value=float(yr))   # column B = 2
    # Write AADT per category (designAADT[1:, :]) transposed? original writes (designAADT(2:end,:))' to D9:Z...
    # designAADT(2:end,:) is (n_categories, n_years). Transpose gives (n_years, n_categories)
    # So we write across columns D (4) to Z (26) – but only as many columns as categories.
    aadt_cats = designAADT[1:, :].T   # shape (n_years, n_categories)
    for i in range(n_years):
        for j, val in enumerate(aadt_cats[i, :]):
            ws_traffic.cell(row=start_row + i, column=4 + j, value=float(val))
    # Write simpleTrafficReport' to AB9:AF...
    # simpleTrafficReport shape? Original simpleTrafficReport' means transposed.
    # Assume simpleTrafficReport is (n_categories_simple, n_years) -> after transpose (n_years, n_categories_simple)
    simple = np.array(simpleTrafficReport).T
    n_simple_cols = simple.shape[1]  # should be ≤ 5 (AB:AF = columns 28 to 32)
    for i in range(n_years):
        for j, val in enumerate(simple[i, :]):
            ws_traffic.cell(row=start_row + i, column=28 + j, value=float(val))

    # ------------------------------------------------------------------
    # Sheet: HMA Layers Temperature
    if runVerbose:
        print("Spreadsheet Export:: Exporting HMA temperature simulation results")
    ws_hm = wb.create_sheet("HMA Layers Temperature")
    n_rows = len(airTemp)   # same as longTimestamp
    start_row = 9
    if n_rows > 65500:
        print("Spreadsheet Export:: WARNING! Extremely long series to be exported, older XLS versions may truncate the data!")
    # Write auxDate (year,month,day,hour) to A9:D...
    for i, (yr, mo, dy, hr) in enumerate(auxDate):
        row = start_row + i
        ws_hm.cell(row=row, column=1, value=yr)
        ws_hm.cell(row=row, column=2, value=mo)
        ws_hm.cell(row=row, column=3, value=dy)
        ws_hm.cell(row=row, column=4, value=hr)
    # Write airTemp to column E (5)
    for i, val in enumerate(airTemp):
        ws_hm.cell(row=start_row + i, column=5, value=float(val))
    # Write asphLyrTemp to columns F:I (6-9) – each column is one layer
    # asphLyrTemp shape: (n_rows, n_layers). Write each layer to successive columns.
    for i in range(n_rows):
        for j, val in enumerate(asphLyrTemp[i, :]):
            if j < 4:   # columns F:I = 4 layers max
                ws_hm.cell(row=start_row + i, column=6 + j, value=float(val))

    # ------------------------------------------------------------------
    # Sheet: Infiltration Runoff
    if runVerbose:
        print("Spreadsheet Export:: Exporting Infiltration & Runoff module results")
    ws_inf = wb.create_sheet("Infiltration Runoff")
    # Compute auxDate for shortTimestamp (M,)
    # shortTimestamp is likely MATLAB datenum; convert to datevec (year,month,day,hour)
    if len(shortTimestamp) > 0:
        auxDate_short = np.array([
            [d.year, d.month, d.day, d.hour]
            for d in num2date(shortTimestamp)
        ]).astype(int)
    else:
        auxDate_short = np.empty((0,4), dtype=int)
    M = termination  # length of short series
    start_row = 9
    # Write year,month,day,hour to A9:D...
    for i in range(M):
        if i < len(auxDate_short):
            yr, mo, dy, hr = auxDate_short[i]
            ws_inf.cell(row=start_row + i, column=1, value=yr)
            ws_inf.cell(row=start_row + i, column=2, value=mo)
            ws_inf.cell(row=start_row + i, column=3, value=dy)
            ws_inf.cell(row=start_row + i, column=4, value=hr)
    # Write shortRainfall to column E (5)
    for i in range(M):
        ws_inf.cell(row=start_row + i, column=5, value=float(shortRainfall[i]))
    # surfaceInfiltration column F (6)
    for i in range(M):
        ws_inf.cell(row=start_row + i, column=6, value=float(surfaceInfiltration[i]))
    # surfaceRunoff column G (7)
    for i in range(M):
        ws_inf.cell(row=start_row + i, column=7, value=float(surfaceRunoff[i]))
    # layersMoisture to columns I:M (9-13) – assuming 5 layers max
    for i in range(M):
        for j, val in enumerate(layersMoisture[i, :]):
            if j < 5:
                ws_inf.cell(row=start_row + i, column=9 + j, value=float(val))
    # MR to columns O:S (15-19) – assuming 5 layers
    for i in range(M):
        for j, val in enumerate(MR[i, :]):
            if j < 5:
                ws_inf.cell(row=start_row + i, column=15 + j, value=float(val))

    # ------------------------------------------------------------------
    # Sheet: Distress Prediction
    if runVerbose:
        print("Spreadsheet Export:: Exporting Predicted Distresses")
    ws_dist = wb.create_sheet("Distress Prediction")
    # Write timestamp again (same auxDate_short) to A9:D...
    for i in range(M):
        if i < len(auxDate_short):
            yr, mo, dy, hr = auxDate_short[i]
            ws_dist.cell(row=start_row + i, column=1, value=yr)
            ws_dist.cell(row=start_row + i, column=2, value=mo)
            ws_dist.cell(row=start_row + i, column=3, value=dy)
            ws_dist.cell(row=start_row + i, column=4, value=hr)
    # Write rutDepth (last column) to column E (5)
    rut_last = rutDepth[:, -1] if rutDepth.ndim > 1 else rutDepth
    for i in range(M):
        ws_dist.cell(row=start_row + i, column=5, value=float(rut_last[i]))
    # Write topDownCrack (first column?) original uses topDownCrack(:,1) -> column F (6)
    tdc = topDownCrack[:, 0] if topDownCrack.ndim > 1 else topDownCrack
    for i in range(M):
        ws_dist.cell(row=start_row + i, column=6, value=float(tdc[i]))
    # Write alligatorCrack (first column) -> column G (7)
    alc = alligatorCrack[:, 0] if alligatorCrack.ndim > 1 else alligatorCrack
    for i in range(M):
        ws_dist.cell(row=start_row + i, column=7, value=float(alc[i]))
    # Write IRI -> column J (10)
    for i in range(M):
        ws_dist.cell(row=start_row + i, column=10, value=float(IRI[i]))
    # Write PSI -> column K (11)
    for i in range(M):
        ws_dist.cell(row=start_row + i, column=11, value=float(PSI[i]))

    # Save the workbook
    wb.save(filename)
    if runVerbose:
        print(f"Export completed to {filename}")

# ----------------------------------------------------------------------
# Example usage (assuming you have all variables defined):
# export_simulation_results(
#     filename='results.xlsx',
#     saveDataName='Simulation_Run_1',
#     longTimestamp=...,   # numpy array of MATLAB datenums
#     airTemp=...,
#     humidity=...,
#     windSpd=...,
#     rainFall=...,
#     sunRad=...,
#     designAADT=...,
#     simpleTrafficReport=...,
#     asphLyrTemp=...,
#     shortTimestamp=...,
#     shortRainfall=...,
#     surfaceInfiltration=...,
#     surfaceRunoff=...,
#     layersMoisture=...,
#     MR=...,
#     rutDepth=...,
#     topDownCrack=...,
#     alligatorCrack=...,
#     IRI=...,
#     PSI=...,
#     termination=len(shortTimestamp)
# )