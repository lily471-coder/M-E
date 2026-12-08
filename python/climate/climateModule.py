#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CLIMATE EFFECTS MODULE for flexible pavements
对应原MATLAB脚本：climateModule.txt
功能：计算降雨入渗、地表径流、路面各层湿度（粒料层+子路基）
假设：无冻胀现象，忽略冻融影响
单位：体积计算基于1m×1m单元格，单位为m³/12h/m²或m³/m²
"""
import numpy as np
from scipy.interpolate import interp1d

def run_climate_module(k, short_timestamp, long_timestamp, rain_fall, top_down_crack, alligator_crack, 
                       granular_KSWCC, gran_humidity, pave_layers_number, AC_layers_number, pave_depths, 
                       pave_cross_slope, run_verbose):
    """
    气候模块主函数
    参数：
        k: 当前时间步（short_timestamp索引，从1开始，对应原MATLAB逻辑）
        short_timestamp: 12小时级时间戳（numpy数组）
        long_timestamp: 小时级时间戳（numpy数组）
        rain_fall: 小时级降雨量（mm，numpy数组）
        top_down_crack: 自上而下开裂数据（m/km，numpy数组，shape=(termination,1)）
        alligator_crack: 鳄鱼开裂数据（%，numpy数组，shape=(termination, AC_layers_number)）
        granular_KSWCC: 粒料非饱和导水率数据（shape=(n_points, 3, n_layers)，对应原granularKSWCC）
        gran_humidity: 粒料湿度参数（%，numpy数组，shape=(n_layers, 3)：最优湿度、饱和度、体积含水率）
        pave_layers_number: 总路面层数
        AC_layers_number: AC层数量
        pave_depths: 各层厚度（cm，numpy数组）
        pave_cross_slope: 路面横坡（%）
        run_verbose: 冗余输出开关（bool）
    返回：
        surface_runoff_k: 当前时间步地表径流（mm/12h）
        surface_infiltration_k: 当前时间步地表入渗（mm/12h）
        layers_moisture_k: 当前时间步各层湿度（%体积含量，numpy数组）
        lateral_runoff_k: 当前时间步侧向径流（m³/m²/12h，numpy数组）
        short_rainfall_k: 当前时间步累计降雨量（mm/12h）
    """
    # ---------------------- 1. 裂缝长度计算（用于入渗率）----------------------
    if k == 1:
        # 初始状态无裂缝
        total_cracks = 0.0
    else:
        # 鳄鱼裂缝（0.1m×0.1m单元格）+ 自上而下裂缝（m/km转换为m/m²）
        total_cracks = 0.001 * top_down_crack[k-2, 0] + alligator_crack[k-2, 0] * (4 * 0.1)

    # ---------------------- 2. 12小时累计降雨量计算 ----------------------
    # 找到当前short_timestamp对应的long_timestamp索引
    where_in_time = np.where(long_timestamp == short_timestamp[k-1])[0]  # Python索引从0开始
    if k == 1:
        # 初始时间步：不足12小时，按比例外推
        interval_rainfall = 0.001 * 12 / len(where_in_time) * np.sum(rain_fall[:where_in_time[-1]+1])
    else:
        # 正常时间步：前12小时累计降雨（转换为m³/m²/12h）
        start_idx = max(0, where_in_time[-1] - 11)
        interval_rainfall = 0.001 * np.sum(rain_fall[start_idx:where_in_time[-1]+1])

    # ---------------------- 3. 入渗与径流计算 ----------------------
    # HMA路面单位裂缝入渗率（m³/h，源自FHWA RD 90-033公式21）
    inf_rate_HMA = 0.1 * (0.305 ** 2)
    # 12小时最大入渗量（入渗量≤降雨量）
    interval_infiltration = min(interval_rainfall, total_cracks * inf_rate_HMA * 12)
    # 地表径流（m³/m²/12h → 转换为mm/12h）
    surface_runoff_k = 1000 * (interval_rainfall - interval_infiltration)
    # 入渗量和降雨量存储（mm/12h）
    surface_infiltration_k = 1000 * interval_infiltration
    short_rainfall_k = 1000 * interval_rainfall

    # ---------------------- 4. 粒料层+子路基湿度计算 ----------------------
    delta_time = 3600 * 12  # 时间步长（秒）
    num_layers_for_moisture = 1 + pave_layers_number - AC_layers_number  # 湿度分析层数（粒料层+子路基）
    # 非AC层厚度（cm→m）
    layers_moisture_thickness = pave_depths[-num_layers_for_moisture:] / 100
    # 饱和体积含量（m³/m²）
    layers_saturation = 0.01 * gran_humidity[:num_layers_for_moisture, 2] * layers_moisture_thickness

    # 初始化前一时间步湿度（m³/m²）
    if k == 1:
        # 初始湿度：最优湿度（%→m³/m²）
        previous_humidity = (0.01 * gran_humidity[:num_layers_for_moisture, 0]) * layers_moisture_thickness
    else:
        # 前一时间步湿度（%体积含量→m³/m²）
        previous_humidity = (0.01 * layers_moisture_prev) * layers_moisture_thickness  # layers_moisture_prev为外部传入的前一步湿度

    # ---------------------- 5. 非饱和导水率插值计算 ----------------------
    k_value = np.zeros(num_layers_for_moisture)  # 各层导水率（m/s）
    for j in range(num_layers_for_moisture):
        if k == 1:
            # 初始状态：用最优湿度插值
            moisture_input = gran_humidity[j, 0]
        else:
            # 前一时间步湿度（%体积含量）
            moisture_input = layers_moisture_prev[j]
        
        # 插值获取导水率（原MATLAB interp1）
        swcc_moisture = granular_KSWCC[:, 1, j]  # 湿度坐标（%体积含量）
        swcc_k = granular_KSWCC[:, 2, j]         # 导水率坐标（m/s）
        interp_func = interp1d(swcc_moisture, swcc_k, kind='linear', fill_value='extrapolate')
        k_value[j] = interp_func(moisture_input)

    # ---------------------- 6. 逐层水分平衡计算 ----------------------
    downward_runoff = interval_infiltration  # 初始向下径流（入渗量）
    layers_moisture_k = np.zeros(num_layers_for_moisture)
    lateral_runoff_k = np.zeros(num_layers_for_moisture)

    for j in range(num_layers_for_moisture):
        # 当前层初始水分（m³/m²）
        moisture_lyr_j_aux = previous_humidity[j]
        
        # 侧向径流计算（不超过当前水分+向下径流）
        lateral_runoff_k[j] = min(
            delta_time * k_value[j] * layers_moisture_thickness[j] * pave_cross_slope / 100,
            moisture_lyr_j_aux + downward_runoff
        )
        moisture_lyr_j_aux -= lateral_runoff_k[j]

        # 向下径流计算（受下一层导水率和饱和度限制）
        if j < num_layers_for_moisture - 1:
            # 非最底层：受下一层导水率和饱和度限制
            downward_runoff_aux = min(
                delta_time * k_value[j+1],
                moisture_lyr_j_aux,
                layers_saturation[j+1] - previous_humidity[j+1]
            )
        else:
            # 最底层（子路基）：仅受自身导水率限制
            downward_runoff_aux = min(
                delta_time * k_value[j],
                moisture_lyr_j_aux
            )
        moisture_lyr_j_aux -= downward_runoff_aux

        # 限制当前层湿度不超过饱和度
        current_humidity = min(moisture_lyr_j_aux, layers_saturation[j])
        # 转换为%体积含量存储
        layers_moisture_k[j] = current_humidity / (layers_moisture_thickness[j] * 1 * 1) * 100
        # 更新向下径流
        downward_runoff = downward_runoff_aux

    if run_verbose:
        print(f"ClimateModule: Time step {k} - Rainfall: {short_rainfall_k:.2f}mm, Infiltration: {surface_infiltration_k:.2f}mm, Runoff: {surface_runoff_k:.2f}mm")

    return surface_runoff_k, surface_infiltration_k, layers_moisture_k, lateral_runoff_k, short_rainfall_k
