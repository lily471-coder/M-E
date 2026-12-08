#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IRI/PSI计算前端
对应原MATLAB脚本：IRIPSICalcFrontEnd.txt
功能：调用气候因子函数，基于MEPDG简化公式计算IRI（国际平整度指数）和PSI（路面服务性能指数）
"""
import numpy as np
from IRIclimateSiteFactor import iri_climate_site_factor

def iri_psi_calc_front_end(k, short_timestamp, long_timestamp, rain_fall, air_temp, 
                           alligator_crack, top_down_crack, rut_depth, gran_pi, initial_iri):
    """
    参数：
        k: 当前时间步（short_timestamp索引，从0开始，适配Python）
        short_timestamp: 12小时级时间戳（numpy数组）
        long_timestamp: 小时级时间戳（numpy数组）
        rain_fall: 小时级降雨量（mm，numpy数组）
        air_temp: 小时级气温（℃，numpy数组）
        alligator_crack: 鳄鱼开裂数据（%，numpy数组，shape=(termination, AC_layers_number)）
        top_down_crack: 自上而下开裂数据（m/km，numpy数组，shape=(termination, 1)）
        rut_depth: 车辙深度（m，numpy数组，shape=(termination, n_layers+1)）
        gran_pi: 粒料塑性指数（numpy数组，子路基为最后一个元素）
        initial_iri: 初始IRI（m/km）
    返回：
        iri_k: 当前时间步IRI（m/km）
        psi_k: 当前时间步PSI（无量纲）
    """
    # ---------------------- 1. 计算气候站点因子（仅首次调用）----------------------
    global temp_fi, rain_avg  # 全局变量避免重复计算
    try:
        temp_fi
    except NameError:
        _, rain_avg, temp_fi = iri_climate_site_factor(long_timestamp, rain_fall, air_temp)

    # ---------------------- 2. 计算站点因子（SF）----------------------
    # 路面年龄（年）
    pave_age = (short_timestamp[k] - short_timestamp[0]) / 365
    # 子路基塑性指数
    sub_gr_pi = gran_pi[-1]
    # AASHTO 2008简化公式
    sf = 0.02003 * (1 + sub_gr_pi) + 0.007947 * (1 + rain_avg / 25.4) + 0.000636 * (1 + temp_fi * 9/5 + 32)
    sf = pave_age * sf

    # ---------------------- 3. 计算IRI（单位转换：m/km）----------------------
    # 自上而下开裂：m/km → ft/mi
    top_down_crack_ftmi = top_down_crack[k, 0] * 1.61 / 0.305
    # 车辙深度：m → 英寸
    rut_depth_inch = rut_depth[k, -1] / 0.0254
    # 初始IRI：m/km → in/mi
    initial_iri_inmi = initial_iri * 1.61 / 0.0254

    # MEPDG简化公式（in/mi）
    iri_inmi = initial_iri_inmi + 0.0150 * sf + 0.400 * alligator_crack[k, 0] + 0.400 * top_down_crack_ftmi + 40.0 * rut_depth_inch
    # 转换为m/km
    iri_k = iri_inmi * 0.0254 / 1.61

    # ---------------------- 4. 计算PSI（Al-Omari和Darter公式）----------------------
    psi_k = 5.00 * np.exp(-0.26 * iri_k)

    return iri_k, psi_k
