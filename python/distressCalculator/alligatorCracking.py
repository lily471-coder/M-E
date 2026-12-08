#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
鳄鱼开裂计算函数（Bottom-Up）
对应原MATLAB脚本：alligatorCracking.txt
功能：基于MEPDG公式计算各AC层鳄鱼开裂损伤
"""
import numpy as np

def alligator_cracking(MLE_strain, axle_passes, z, HMA_layer_depth, E_dyn, HMA_properties):
    """
    参数：
        MLE_strain: 水平应变矩阵（numpy数组，shape=(n_depths, n_radii, n_loads)）
        axle_passes: 轴次（numpy数组，shape=(n_loads,)）
        z: 应变计算深度（m，numpy数组）
        HMA_layer_depth: AC层厚度（cm，numpy数组）
        E_dyn: 动态模量（PSI，numpy数组，shape=(n_layers, n_loads)）
        HMA_properties: AC材料参数（numpy数组，shape=(n_layers, 3)：层厚、空隙率、沥青含量）
    返回：
        alligator_Ni: 允许轴次（numpy数组，shape=(n_layers, n_loads)）
        alligator_damage: 开裂损伤（numpy数组，shape=(n_layers, 1)）
    """
    # ---------------------- 1. 提取材料参数 ----------------------
    air_voids = HMA_properties[:, 1]  # 空隙率（体积%）
    bit_cont = HMA_properties[:, 2]   # 沥青含量（体积%）
    n_layers = len(HMA_layer_depth)
    n_loads = len(axle_passes)

    # ---------------------- 2. 计算MEPDG公式参数 ----------------------
    # M参数（公式3.3.29）
    M = 4.84 * (bit_cont / (air_voids + bit_cont) - 0.69)
    # AC层厚度转换（cm→m）并累加
    HMA_layer_depth_m = HMA_layer_depth * 0.01
    HMA_layer_depth_cumsum = np.cumsum(HMA_layer_depth_m)
    total_HMA_depth = HMA_layer_depth_cumsum[-1]  # 总AC层厚度（m）
    # k1参数（Bottom-Up开裂，公式3.3.30）
    k1 = 0.000398 + 0.003602 * (1 + np.exp(11.02 - 3.49 * total_HMA_depth / 0.0254)) ** (-1)
    k1 = 1 / k1  # 转换为k1倒数

    # ---------------------- 3. 匹配AC层底部深度的应变 ----------------------
    aux_pos_z = np.zeros(n_layers, dtype=int)
    for i in range(n_layers):
        # 找到最接近AC层底部深度的应变索引（允许±0.01m误差）
        layer_bottom_depth = HMA_layer_depth_cumsum[i]
        diff = np.abs(z - layer_bottom_depth)
        aux_pos_z[i] = np.argmin(diff)

    # 提取AC层底部应变（shape=(n_layers, n_radii, n_loads)）
    strain_HMA = MLE_strain[aux_pos_z, :, :]
    n_radii = strain_HMA.shape[1]

    # ---------------------- 4. 计算允许轴次（Nf） ----------------------
    NF = np.zeros_like(strain_HMA)  # shape=(n_layers, n_radii, n_loads)
    alligator_Ni = np.zeros((n_layers, n_loads))

    for i in range(n_loads):
        for j in range(n_radii):
            # MEPDG公式（修正指数错误）
            NF[:, j, i] = (0.00432 * k1) * (10 ** M) * (np.abs(strain_HMA[:, j, i]) ** (-3.9492)) * (E_dyn[:, i] ** (-1.281))
        
        # 找到每个荷载等级下最小允许轴次对应的径向位置
        min_NF = np.min(NF[:, :, i], axis=1)
        for layer in range(n_layers):
            min_col = np.argmin(NF[layer, :, i])
            alligator_Ni[layer, i] = NF[layer, min_col, i]

    # ---------------------- 5. 计算开裂损伤 ----------------------
    alligator_ratios = np.zeros((n_layers, n_loads))
    alligator_damage = np.zeros((n_layers, 1))

    for i in range(n_layers):
        # 轴次比（实际轴次/允许轴次）
        alligator_ratios[i, :] = axle_passes / alligator_Ni[i, :]
        # 损伤累加
        alligator_damage[i] = np.sum(alligator_ratios[i, :])

    return alligator_Ni, alligator_damage
