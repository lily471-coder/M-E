#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
气候模拟函数
对应原MATLAB脚本：climateSimulator.txt
功能：基于INIA气象站数据，用距离平方插值生成项目点虚拟气象站数据
"""
import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat

def simulate_climate(project_x, project_y, verbose, force_recalc_matrix, is_this_octave):
    """
    参数：
        project_x: 项目经度（度）
        project_y: 项目纬度（度）
        verbose: 冗余输出开关（int/bool）
        force_recalc_matrix: 是否强制重新计算（bool）
        is_this_octave: 是否为Octave环境（bool，用于区分缓存文件）
    返回：
        climate_matrix: 插值后的气候数据矩阵（numpy数组，shape=(n_hours, 6)：timestamp, temp, hum, wspd, rain, srad）
    """
    verbose = bool(verbose)
    # ---------------------- 1. 加载缓存检查 ----------------------
    if is_this_octave:
        cache_file = 'climateMatrixCachedOCT.mat'
    else:
        cache_file = 'climateMatrixCachedMAT.mat'

    try:
        # 加载缓存
        cache_data = loadmat(cache_file)
        old_x = cache_data['oldX'][0, 0]
        old_y = cache_data['oldY'][0, 0]
        old_climate_matrix = cache_data['oldClimateMatrix']
        # 检查是否可复用缓存
        if old_x == project_x and old_y == project_y and not force_recalc_matrix:
            if verbose:
                print("climateSimulator:: using cached Level-2 site's climate record")
            return old_climate_matrix
    except FileNotFoundError:
        # 无缓存，需重新计算
        pass

    if verbose and force_recalc_matrix:
        print("climateSimulator:: order to recalculate site's climate record received.")

    # ---------------------- 2. 加载INIA气象站数据 ----------------------
    if verbose:
        print("climateSimulator:: loading INIA Weather stations climate database")

    # 加载气象站数据（MATLAB/Octave格式）
    if is_this_octave:
        inia_data = loadmat('./dataFiles/INIAClimateOctave.mat')
    else:
        inia_data = loadmat('./dataFiles/INIAClimateMATLAB.mat')

    # 提取8个气象站数据（结构体内嵌数据）
    stations = ['INIA_LE', 'INIA_LB', 'INIA_33', 'INIA_Tbo', 'INIA_Dur', 'INIA_Gle', 'INIA_SG', 'INIA_RO']
    station_data = {}
    for station in stations:
        # 提取位置和气候数据
        loc = inia_data[station][0, 0]['Location'][0]
        station_data[station] = {
            'x': loc[0],
            'y': loc[1],
            'timestamp': inia_data[station][0, 0]['timestamp'].flatten(),
            'temp': inia_data[station][0, 0]['temp'].flatten(),
            'rain': inia_data[station][0, 0]['rain'].flatten(),
            'wspd': inia_data[station][0, 0]['wspd'].flatten(),
            'srad': inia_data[station][0, 0]['srad'].flatten(),
            'hum': inia_data[station][0, 0]['hum'].flatten()
        }

    # ---------------------- 3. 计算项目点到各气象站的距离平方 ----------------------
    dist_sq = {}
    for station in stations:
        dx = project_x - station_data[station]['x']
        dy = project_y - station_data[station]['y']
        dist_sq[station] = dx**2 + dy**2

    # ---------------------- 4. 生成时间戳范围（2010-2018小时级）----------------------
    if verbose:
        print("climateSimulator:: initialize virtual weather station variables. Simulating 2010-2018 period")

    start_date = pd.Timestamp('2010-01-01 00:00:00')
    end_date = pd.Timestamp('2019-01-01 00:00:00')
    timestamp = pd.date_range(start=start_date, end=end_date, freq='H')
    n_le = len(timestamp)
    # 转换为MATLAB datenum格式
    timestamp_datenum = (timestamp - pd.Timestamp('0000-01-01')).dt.total_seconds() / (24 * 3600)

    # 初始化气候变量数组
    temp = np.zeros(n_le)
    rain = np.zeros(n_le)
    wspd = np.zeros(n_le)
    srad = np.zeros(n_le)
    hum = np.zeros(n_le)

    if verbose:
        print("climateSimulator:: calculating virtual weather station variables")

    # ---------------------- 5. 逐时插值计算 ----------------------
    for i in range(n_le):
        if verbose and (i % 1000 == 0):
            progress = 100 * i / n_le
            print(f"climateSimulator:: Completed {progress:.1f} percent")

        # 当前时间戳（MATLAB格式）
        current_datenum = timestamp_datenum[i]
        # 存储各站有效数据和二进制标记
        station_vals = {
            'temp': [], 'rain': [], 'wspd': [], 'srad': [], 'hum': [],
            'bin': [], 'dist_sq_inv': []
        }

        for station in stations:
            # 找到当前时间戳在该站数据中的位置
            pos = np.where(station_data[station]['timestamp'] == current_datenum)[0]
            if len(pos) == 0:
                # 无数据，标记为0
                station_vals['temp'].append(0)
                station_vals['rain'].append(0)
                station_vals['wspd'].append(0)
                station_vals['srad'].append(0)
                station_vals['hum'].append(0)
                station_vals['bin'].append(0)
                station_vals['dist_sq_inv'].append(0)
                continue

            # 提取数据并检查非空
            pos = pos[0]
            t = station_data[station]['temp'][pos] if not np.isnan(station_data[station]['temp'][pos]) else 0
            r = station_data[station]['rain'][pos] if not np.isnan(station_data[station]['rain'][pos]) else 0
            w = station_data[station]['wspd'][pos] if not np.isnan(station_data[station]['wspd'][pos]) else 0
            sr = station_data[station]['srad'][pos] if not np.isnan(station_data[station]['srad'][pos]) else 0
            h = station_data[station]['hum'][pos] if not np.isnan(station_data[station]['hum'][pos]) else 0

            # 二进制标记（所有变量均有效）
            bin_val = 1 if (t != 0 and r != 0 and w != 0 and sr != 0 and h != 0) else 0
            # 距离平方的倒数（权重）
            dist_inv = 1 / dist_sq[station] if dist_sq[station] != 0 else 0

            # 存储数据
            station_vals['temp'].append(t)
            station_vals['rain'].append(r)
            station_vals['wspd'].append(w)
            station_vals['srad'].append(sr)
            station_vals['hum'].append(h)
            station_vals['bin'].append(bin_val)
            station_vals['dist_sq_inv'].append(dist_inv)

        # 转换为numpy数组
        bin_arr = np.array(station_vals['bin'])
        dist_inv_arr = np.array(station_vals['dist_sq_inv'])
        weight = bin_arr * dist_inv_arr
        total_weight = np.sum(weight)

        if total_weight == 0:
            # 无有效数据，保持默认值0
            continue

        # 加权平均插值
        temp[i] = np.sum(weight * np.array(station_vals['temp'])) / total_weight
        rain[i] = np.sum(weight * np.array(station_vals['rain'])) / total_weight
        wspd[i] = np.sum(weight * np.array(station_vals['wspd'])) / total_weight
        srad[i] = np.sum(weight * np.array(station_vals['srad'])) / total_weight
        hum[i] = np.sum(weight * np.array(station_vals['hum'])) / total_weight

    # ---------------------- 6. 组合输出矩阵并缓存 ----------------------
    if verbose:
        print("climateSimulator:: Exporting simulated climate variables")

    climate_matrix = np.column_stack([timestamp_datenum, temp, hum, wspd, rain, srad])

    # 保存缓存
    old_x = project_x
    old_y = project_y
    old_climate_matrix = climate_matrix
    savemat(cache_file, {
        'oldX': old_x,
        'oldY': old_y,
        'oldClimateMatrix': old_climate_matrix
    })

    return climate_matrix
