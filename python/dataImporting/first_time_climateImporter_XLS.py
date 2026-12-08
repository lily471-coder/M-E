import os
import numpy as np
import pandas as pd
from datetime import datetime
from matplotlib.dates import date2num
import scipy.io as sio

# 消除 pandas 警告
pd.set_option('future.no_silent_downcasting', True)


def main():
    print('starting up First-time climate data importer')

    # ------------------------------------------------------------------
    # Station metadata
    stations = {
        'LE': {
            'name': 'La Estanzuela',
            'location': [436327.9253, 6200235.5018, 72],
            'file': 'INIA_LE.ods',
            'wspd_col': 8,
            'rain_col': 7,
        },
        'LB': {
            'name': 'Las Brujas',
            'location': [560465.9452, 6163137.9443, 29],
            'file': 'INIA_LB.ods',
            'wspd_col': 7,
            'rain_col': 8,
        },
        '33': {
            'name': 'Treinta y Tres',
            'location': [734091.6752, 6316794.8323, 57],
            'file': 'INIA_33.ods',
            'wspd_col': 8,
            'rain_col': 7,
        },
        'Tbo': {
            'name': 'Tacuarembo',
            'location': [611179.8412, 6491232.6381, 143],
            'file': 'INIA_Tbo.ods',
            'wspd_col': 8,
            'rain_col': 7,
        },
        'Dur': {
            'name': 'Durazno',
            'location': [544344.3630, 6313843.9710, 90],
            'file': 'INIA_Dur.ods',
            'wspd_col': 8,
            'rain_col': 7,
        },
        'Gle': {
            'name': 'Glencoe',
            'location': [487380.5105, 6458909.9269, 111],
            'file': 'INIA_Gle.ods',
            'wspd_col': 8,
            'rain_col': 7,
        },
        'SG': {
            'name': 'Salto Grande',
            'location': [415197.1076, 6539824.5511, 47],
            'file': 'INIA_SG.ods',
            'wspd_col': 8,
            'rain_col': 7,
        },
        'RO': {
            'name': 'Rocha',
            'location': [737562.7296, 6169126.4819, 19],
            'file': 'INIA_RO.ods',
            'wspd_col': 8,
            'rain_col': 7,
        }
    }

    # 你指定的绝对路径
    base_dir = r'F:\平常\大论文\python\Product-Two Library\INIA climate data'
    data_to_save = {}

    # Process each station
    for code, info in stations.items():
        file_path = os.path.join(base_dir, info['file'])
        print(f'Reading climate data for INIA {info["name"]}')

        # 读取文件
        df = pd.read_excel(file_path, engine='odf', sheet_name=0,
                           header=None, skiprows=4, usecols='A:J')

        # 清理空格、空值
        df = df.replace(r'^\s*$', np.nan, regex=True)
        df = df.infer_objects(copy=False)

        # 转数字
        raw = df.astype(float).values

        # 提取时间列
        month = raw[:, 0]
        day = raw[:, 1]
        year = raw[:, 2]
        hour = raw[:, 3]

        # ===================== 核心修复：过滤无效时间行 =====================
        # 只保留 年>1900，月1-12，日1-31，时0-23 的有效行
        valid_mask = (year > 1900) & (month >= 1) & (month <= 12) & \
                     (day >= 1) & (day <= 31) & (hour >= 0) & (hour <= 23)

        # 过滤所有无效数据
        raw = raw[valid_mask]
        # ====================================================================

        # 重新提取有效数据
        month = raw[:, 0].astype(int)
        day = raw[:, 1].astype(int)
        year = raw[:, 2].astype(int)
        hour = raw[:, 3].astype(int)
        temp = raw[:, 4]
        hum = raw[:, 5]
        rain = raw[:, info['rain_col'] - 1]
        wspd = raw[:, info['wspd_col'] - 1]
        srad = raw[:, 9]

        # 生成时间
        dates = [datetime(y, m, d, h, 0, 0)
                 for y, m, d, h in zip(year, month, day, hour)]
        timestamp = date2num(dates).reshape(-1, 1)

        # 保存结构
        station_struct = {
            'Name': info['name'],
            'Location': np.array(info['location'], dtype=np.float64),
            'timestamp': timestamp,
            'temp': temp.reshape(-1, 1),
            'hum': hum.reshape(-1, 1),
            'wspd': wspd.reshape(-1, 1),
            'rain': rain.reshape(-1, 1),
            'srad': srad.reshape(-1, 1)
        }

        data_to_save[f'INIA_{code}'] = station_struct

    # 输出 mat 文件
    output_dir = './dataFiles'
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, 'INIAClimate.mat')
    sio.savemat(output_file, data_to_save, long_field_names=True)
    print('✅ Completed successfully!')


if __name__ == '__main__':
    main()