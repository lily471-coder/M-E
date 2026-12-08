#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IRI气候站点因子计算函数
对应原MATLAB脚本：IRIclimateSiteFactor.txt
功能：计算IRI所需的气候相关参数（月降雨标准差、年平均降雨、年平均冻结指数）
"""
import numpy as np
import pandas as pd

def iri_climate_site_factor(timestamp, rain, temperature):
    """
    参数：
        timestamp: 时间戳（MATLAB datenum格式，numpy数组）
        rain: 降雨量记录（mm，numpy数组）
        temperature: 气温记录（℃，numpy数组）
    返回：
        monthly_rain_std: 月总降雨量标准差（mm）
        avg_annual_rain: 平均年降雨量（mm）
        temp_fi: 平均年冻结指数（℃，日平均最高温-日平均最低温）
    """
    # ---------------------- 1. 时间戳转换（MATLAB datenum→pandas datetime）----------------------
    timestamp_datetime = pd.to_datetime(timestamp - 719529, unit='D')  # 适配MATLAB datenum起始点（0000-01-01→1970-01-01偏移）
    time_matrix = np.column_stack([
        timestamp_datetime.year.values,
        timestamp_datetime.month.values,
        timestamp_datetime.day.values,
        timestamp_datetime.hour.values
    ])
    year_start = time_matrix[0, 0]
    year_end = time_matrix[-1, 0]

    # ---------------------- 2. 计算平均年降雨量 ----------------------
    if year_end > year_start:
        aux_years = np.arange(year_start, year_end + 1)
    else:
        aux_years = np.array([year_start])

    ann_rain = np.zeros(len(aux_years))
    if len(aux_years) == 1:
        # 单年设计：外推至365天
        ann_rain[0] = np.sum(rain) * 365 * 24 / len(timestamp)
        avg_annual_rain = ann_rain[0]
    else:
        # 多年设计：逐 year 累计并外推
        year_no = 0
        aux_day_counter = 1
        ann_rain[year_no] = rain[0]
        aux_year_id = aux_years[0]

        for j in range(1, len(timestamp)):
            current_year = time_matrix[j, 0]
            if j < len(timestamp) - 1:
                if aux_year_id == current_year:
                    ann_rain[year_no] += rain[j]
                    aux_day_counter += 1
                else:
                    # 外推至全年（365天×24小时）
                    ann_rain[year_no] = ann_rain[year_no] * 365 * 24 / aux_day_counter
                    year_no += 1
                    aux_day_counter = 1
                    ann_rain[year_no] = rain[j]
                    aux_year_id = current_year
            else:
                # 最后一个时间步
                ann_rain[year_no] = ann_rain[year_no] * 365 * 24 / aux_day_counter

        avg_annual_rain = np.mean(ann_rain)

    # ---------------------- 3. 计算月降雨量标准差 ----------------------
    # 计算总月数（含跨年）
    month_start = time_matrix[0, 1]
    month_end = time_matrix[-1, 1] + 12 * (year_end - year_start)
    aux_months = np.arange(month_start, month_end + 1)
    mon_rain = np.zeros(len(aux_months))

    # 逐 month 累计并外推
    month_no = 0
    aux_day_counter = 1
    mon_rain[month_no] = rain[0]
    aux_mon_id = aux_months[0]

    for j in range(1, len(timestamp)):
        current_year = time_matrix[j, 0]
        current_month = time_matrix[j, 1]
        current_mon_id = current_month + 12 * (current_year - year_start)

        if j < len(timestamp) - 1:
            if aux_mon_id == current_mon_id:
                mon_rain[month_no] += rain[j]
                aux_day_counter += 1
            else:
                # 外推至全月（30天×24小时）
                mon_rain[month_no] = mon_rain[month_no] * 30 * 24 / aux_day_counter
                month_no += 1
                aux_day_counter = 1
                mon_rain[month_no] = rain[j]
                aux_mon_id = current_mon_id
        else:
            # 最后一个时间步
            mon_rain[month_no] = mon_rain[month_no] * 30 * 24 / aux_day_counter

    monthly_rain_std = np.std(mon_rain)

    # ---------------------- 4. 计算年平均冻结指数 ----------------------
    # 步骤A：计算每日最高/最低/平均气温
    day_start = np.floor(timestamp[0])
    day_end = np.floor(timestamp[-1])
    aux_days = np.arange(day_start, day_end + 1)
    tavg_day = np.zeros(len(aux_days))

    # 初始化当日温度极值
    tmax_day = temperature[0]
    tmin_day = temperature[0]
    day_no = 0
    aux_day_id = day_start

    for j in range(1, len(timestamp)):
        current_day = np.floor(timestamp[j])
        if j < len(timestamp) - 1:
            if aux_day_id == current_day:
                tmax_day = max(tmax_day, temperature[j])
                tmin_day = min(tmin_day, temperature[j])
            else:
                # 计算当日平均气温
                tavg_day[day_no] = (tmax_day + tmin_day) / 2
                day_no += 1
                aux_day_id = aux_days[day_no]
                tmax_day = temperature[j]
                tmin_day = temperature[j]
        else:
            # 最后一个时间步
            tavg_day[day_no] = (tmax_day + tmin_day) / 2

    # 步骤B：计算每年冻结指数（年平均最高温-年平均最低温）
    day_year = pd.to_datetime(aux_days - 719529, unit='D').year.values
    annual_fi = np.zeros(len(aux_years))

    for i in range(len(aux_years)):
        year_mask = (day_year == aux_years[i])
        if np.any(year_mask):
            max_tavg = np.max(tavg_day[year_mask])
            min_tavg = np.min(tavg_day[year_mask])
            annual_fi[i] = max_tavg - min_tavg
        else:
            annual_fi[i] = 0

    temp_fi = np.mean(annual_fi)

    return monthly_rain_std, avg_annual_rain, temp_fi
