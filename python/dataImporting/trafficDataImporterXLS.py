import numpy as np
import pandas as pd

def import_traffic_data(dataImport_file):
    """
    Imports traffic data from the 'dataImport' Excel file.
    Replicates the MATLAB code using xlsread.
    """
    df_count = pd.read_excel(dataImport_file, sheet_name='trafficCountInput', header=None)
    df_load = pd.read_excel(dataImport_file, sheet_name='trafficLoadInput', header=None)

    # Helper to extract a rectangular range by Excel notation
    def extract_range(df, range_str):
        import re
        # ✅ 修复：更宽松、更稳定的正则表达式，支持大小写
        match = re.match(r'([A-Za-z]+)(\d+)\s*:\s*([A-Za-z]+)(\d+)', range_str.strip().upper())
        if not match:
            raise ValueError(f"Invalid range format: {range_str}")
        start_col_str, start_row_str, end_col_str, end_row_str = match.groups()
        start_row = int(start_row_str) - 1
        end_row = int(end_row_str) - 1
        start_col = column_letter_to_index(start_col_str)
        end_col = column_letter_to_index(end_col_str)

        sub = df.iloc[start_row:end_row+1, start_col:end_col+1]
        sub = sub.apply(pd.to_numeric, errors='coerce').values
        return sub

    def column_letter_to_index(letter):
        letter = letter.upper()
        index = 0
        for ch in letter:
            index = index * 26 + (ord(ch) - ord('A') + 1)
        return index - 1

    # --- Read basic vectors ---
    AADTbaseYear = extract_range(df_count, 'G19:G41')
    AADTGrowthRate = extract_range(df_count, 'E19:E41')
    AADTSpeed = extract_range(df_count, 'I19:I41')
    AADTLevelOfInput = extract_range(df_count, 'M10:M11')

    # --- Conditional reading ---
    if AADTLevelOfInput[0, 0] == 1:
        AADTMonthlyDistr = extract_range(df_count, 'C49:N71')
        AADTDailyDistr   = extract_range(df_count, 'T49:Z71')
        AADTHourlyDistr  = extract_range(df_count, 'BF49:BH71')
    else:
        AADTMonthlyDistr = extract_range(df_count, 'C79:N101')
        AADTDailyDistr   = extract_range(df_count, 'T79:Z101')
        AADTHourlyDistr  = extract_range(df_count, 'BF79:BH101')

    # --- Read weight records ---
    level = int(AADTLevelOfInput[0, 0])
    if level == 1:
        trafficAxleLoad = extract_range(df_load, 'G13:S104')
        trafficLoadPerc = extract_range(df_load, 'E13:E105')
    elif level == 2:
        trafficAxleLoad = extract_range(df_load, 'G113:S204')
        trafficLoadPerc = extract_range(df_load, 'E113:E204')
    elif level == 3:
        trafficAxleLoad = extract_range(df_load, 'G213:S304')
        trafficLoadPerc = extract_range(df_load, 'E213:E304')
    else:
        raise ValueError(f"Unsupported AADTLevelOfInput: {level}")

    traffic_data = {
        'AADTbaseYear': AADTbaseYear,
        'AADTGrowthRate': AADTGrowthRate,
        'AADTSpeed': AADTSpeed,
        'AADTLevelOfInput': AADTLevelOfInput,
        'AADTMonthlyDistr': AADTMonthlyDistr,
        'AADTDailyDistr': AADTDailyDistr,
        'AADTHourlyDistr': AADTHourlyDistr,
        'trafficAxleLoad': trafficAxleLoad,
        'trafficLoadPerc': trafficLoadPerc,
    }
    return traffic_data

if __name__ == '__main__':
    # 文件路径（和脚本同一目录）
    file_path = r'F:\平常\大论文\python\dataImport.xlsx'
    data = import_traffic_data(file_path)
    print("AADTbaseYear shape:", data['AADTbaseYear'].shape)
    print("trafficAxleLoad shape:", data['trafficAxleLoad'].shape)
    print("✅ 数据读取成功！")