import os
import numpy as np
import pandas as pd
from datetime import datetime
from matplotlib.dates import date2num
import scipy.io as sio

# 关闭警告
pd.set_option('future.no_silent_downcasting', True)

# ----------------------------------------------------------------------
# Station metadata
stations = {
    'LE': {'name': 'La Estanzuela',   'location': [436327.9253, 6200235.5018, 72]},
    'LB': {'name': 'Las Brujas',      'location': [560465.9452, 6163137.9443, 29]},
    '33': {'name': 'Treinta y Tres',  'location': [734091.6752, 6316794.8323, 57]},
    'Tbo': {'name': 'Tacuarembo',     'location': [611179.8412, 6491232.6381, 143]},
    'Dur': {'name': 'Durazno',        'location': [544344.3630, 6313843.9710, 90]},
    'Gle': {'name': 'Glencoe',        'location': [487380.5105, 6458909.9269, 111]},
    'SG': {'name': 'Salto Grande',    'location': [415197.1076, 6539824.5511, 47]},
    'RO': {'name': 'Rocha',           'location': [737562.7296, 6169126.4819, 19]}
}

output_dict = {}

# ====================== 你的路径 ======================
base_path = r'F:\平常\大论文\python\Product-Two Library\INIA climate data'
# ======================================================

# ----------------------------------------------------------------------
for code, info in stations.items():
    filename = f'INIA_{code}.ods'
    filepath = os.path.join(base_path, filename)
    print(f'Reading climate data for INIA {info["name"]}')

    # 读取
    df = pd.read_excel(filepath, engine='odf', sheet_name=0,
                       header=None, skiprows=4, usecols='A:J')

    # 清理空格
    df = df.replace(r'^\s*$', np.nan, regex=True)

    # 全部转数字
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # ====================== 【终极修复：强制过滤合法时间】 ======================
    # 只保留：年份>1000，月份1-12，日期1-31，小时0-23
    df = df[
        (df[2] > 1000) &
        (df[0] >= 1) & (df[0] <= 12) &
        (df[1] >= 1) & (df[1] <= 31) &
        (df[3] >= 0) & (df[3] <= 23)
    ].copy()
    # ==========================================================================

    # 提取时间
    month = df[0].astype(int)
    day   = df[1].astype(int)
    year  = df[2].astype(int)
    hour  = df[3].astype(int)

    # 时间转换
    dates = [datetime(y, m, d, h, 0, 0) for y, m, d, h in zip(year, month, day, hour)]
    timestamps = date2num(dates).reshape(-1, 1)

    # 气象数据
    temp = df[4].values.astype(np.float64).reshape(-1, 1)
    hum  = df[5].values.astype(np.float64).reshape(-1, 1)
    rain = df[6].values.astype(np.float64).reshape(-1, 1)
    wspd = df[7].values.astype(np.float64).reshape(-1, 1)
    srad = df[9].values.astype(np.float64).reshape(-1, 1)

    # 保存
    struct_name = f'INIA_{code}'
    output_dict[struct_name] = {
        'Name': info['name'],
        'Location': np.array(info['location']),
        'timestamp': timestamps,
        'temp': temp, 'hum': hum, 'wspd': wspd, 'rain': rain, 'srad': srad
    }

# 保存MAT
save_path = './dataFiles/INIAClimate.mat'
os.makedirs(os.path.dirname(save_path), exist_ok=True)
sio.savemat(save_path, output_dict)
print('✅ 全部成功完成！')