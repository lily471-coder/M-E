#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自上而下开裂计算函数
对应原MATLAB脚本：topDownCracking.txt
功能：基于MEPDG公式计算AC层自上而下开裂损伤（仅表层）
注：原脚本标注功能暂未启用，保留原逻辑
"""
import numpy as np

def top_down_cracking(MLE_strain, axle_passes, HMAlayer_depth, EDyn, HMA_properties):
    """
    参数：
        MLE_strain: 水平应变矩阵（numpy数组，shape=(n_depths, n_radii, n_loads)）
        axle_passes: 轴次（numpy数组，shape=(n_loads,)）
        HMAlayer_depth: AC层厚度（cm，numpy数组）
        EDyn: 动态模量（PSI，numpy数组，shape=(n_layers, n_loads)）
        HMA_properties: AC材料参数（numpy数组，shape=(n_layers, 3)：层厚、空隙率、沥青含量）
    返回：
        top_down_Ni: 允许轴次（numpy数组，shape=(1, n_loads)）
        top_down_damage: 开裂损伤（numpy数组，shape=(1, 1)）
    """
    # ---------------------- 1. 提取表层材料参数 ----------------------
    air_voids = HMA_properties[0, 1]  # 表层空隙率（体积%）
    bit_cont = HMA_properties[0, 3]   # 表层沥青含量（体积%）
    M = 4.84 * (bit_cont / (air_voids + bit_cont) - 0.69)  # MEPDG公式参数

    # ---------------------- 2. 计算k1参数（MEPDG附录II公式27）----------------------
    HMAlayer_depth_m = HMAlayer_depth * 0.01  # cm→m
    HMAlayer_depth_cumsum = np.cumsum(HMAlayer_depth_m)
    total_hma_depth = HMAlayer_depth_cumsum[-1]
    k1 = 0.01 + 12.00 * (1 + np.exp(15.676 - 2.8186 * total_hma_depth / 0.0254)) ** (-1)
    k1 = 1 / k1

    # ---------------------- 3. 提取表层应变（z=0，路面表面）----------------------
    strain_hma = MLE_strain[0, :, :]  # shape=(n_radii, n_loads)
    n_radii, n_loads = strain_hma.shape

    # ---------------------- 4. 计算允许轴次（Nf）----------------------
    NF = np.zeros((1, n_radii, n_loads))
    top_down_Ni = np.zeros((1, n_loads))

    for i in range(n_loads):
        for j in range(n_radii):
            # MEPDG公式（绝对值避免复数）
            NF[0, j, i] = (0.00432 * k1) * (10**M) * (np.abs(strain_hma[j, i]) ** (-3.9492)) * (EDyn[0, i] ** (-1.281))
        
        # 取最小允许轴次对应的径向位置
        min_NF = np.min(NF[0, :, i])
        min_col = np.argmin(NF[0, :, i])
        top_down_Ni[0, i] = NF[0, min_col, i]

    # ---------------------- 5. 计算开裂损伤 ----------------------
    top_down_ratios = axle_passes / top_down_Ni[0, :]
    top_down_damage = np.sum(top_down_ratios).reshape(1, 1)

    return top_down_Ni, top_down_damage
