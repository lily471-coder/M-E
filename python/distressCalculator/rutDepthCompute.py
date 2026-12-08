#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
车辙计算核心函数
对应原MATLAB脚本：rutDepthCompute.txt
功能：计算AC层、粒料层、子路基的车辙深度和塑性应变（基于MEPDG公式）
"""
import numpy as np

def rut_depth_compute(MLE_strain, axle_passes, z, layer_depth, asph_temp, gran_moisture, gran_density,
                      epl_hma_prev, epl_gran_prev, epl_sg_prev):
    """
    参数：
        MLE_strain: 垂直应变（numpy数组）
        axle_passes: 轴次（标量）
        z: 应变计算深度（m，numpy数组）
        layer_depth: 各层厚度（cm，numpy数组）
        asph_temp: AC层温度（℃，numpy数组，不含表面温度）
        gran_moisture: 粒料层湿度（%体积含量，numpy数组）
        gran_density: 粒料密度（g/cm³，numpy数组）
        epl_hma_prev: 历史AC层塑性应变（numpy数组，-9999表示无历史）
        epl_gran_prev: 历史粒料层塑性应变（numpy数组，-9999表示无历史）
        epl_sg_prev: 历史子路基塑性应变（numpy数组，-9999表示无历史）
    返回：
        rut_depth_hma: AC层车辙（m，numpy数组）
        rut_depth_gran: 粒料层车辙（m，numpy数组）
        rut_depth_sg: 子路基车辙（m，numpy数组）
        epl_hma: 当前AC层塑性应变（numpy数组）
        epl_gran: 当前粒料层塑性应变（numpy数组）
        epl_sg: 当前子路基塑性应变（numpy数组）
    """
    # ---------------------- 1. AC层车辙计算 ----------------------
    n_hma_layers = len(asph_temp)
    layer_depth_hma = layer_depth[:n_hma_layers] / 2.54  # cm→英寸
    aux_total_depth_hma = np.sum(layer_depth_hma)

    # 计算AC层中点深度（英寸）
    midpoints_hma = np.zeros(n_hma_layers)
    aux_pos_z = np.zeros(n_hma_layers, dtype=int)
    for i in range(n_hma_layers):
        if i == 0:
            midpoints_hma[i] = 0.5 * layer_depth_hma[i]
        else:
            midpoints_hma[i] = np.sum(layer_depth_hma[:i]) + 0.5 * layer_depth_hma[i]
        # 找到对应深度的应变索引
        depth_m = midpoints_hma[i] * 0.0254  # 英寸→m
        aux_pos_z[i] = np.argmin(np.abs(z - depth_m))

    # 提取AC层中点应变
    strain_hma = MLE_strain[aux_pos_z]
    # 温度转换（℃→℉）
    asph_temp_f = asph_temp * 18/10 + 32
    # 计算k1z参数
    C1 = -0.1039 * aux_total_depth_hma**2 + 2.4868 * aux_total_depth_hma - 17.342
    C2 = 0.0172 * aux_total_depth_hma**2 - 1.7331 * aux_total_depth_hma + 27.428
    k1z = (C1 + C2 * midpoints_hma) * (0.328196 ** midpoints_hma)

    # 等效轴次（Neq）计算
    if epl_hma_prev[0] != -9999:
        if strain_hma[0] != 0:
            Neq = (10**3.4488) * (np.abs(epl_hma_prev) / np.abs(strain_hma)) * (1 / k1z) * (asph_temp_f ** -1.5606)
            Neq = Neq ** (1 / 0.479244)
        else:
            Neq = np.zeros_like(strain_hma)
    else:
        Neq = np.zeros_like(strain_hma)

    # 修正轴次（避免负Neq）
    axle_passes_hma = axle_passes + Neq if Neq[0] > 0 else axle_passes
    # 塑性应变计算（绝对值避免复数，后还原符号）
    epl_hma = np.abs(strain_hma) * k1z * 10**(-3.4488) * (asph_temp_f ** 1.5606) * (axle_passes_hma ** 0.479244)
    epl_hma = epl_hma * np.sign(strain_hma)
    # 车辙计算（英寸→m）
    aux_rut_hma = layer_depth_hma * epl_hma
    rut_depth_hma = 0.0254 * aux_rut_hma

    # ---------------------- 2. 粒料层车辙计算 ----------------------
    layer_depth_gran = layer_depth[n_hma_layers:-1] / 2.54  # cm→英寸
    n_gran_layers = len(layer_depth_gran)
    midpoints_gran = np.zeros(n_gran_layers)
    aux_pos_z_gran = np.zeros(n_gran_layers, dtype=int)

    for i in range(n_gran_layers):
        if i == 0:
            midpoints_gran[i] = 0.5 * layer_depth_gran[i] + aux_total_depth_hma
        else:
            midpoints_gran[i] = aux_total_depth_hma + np.sum(layer_depth_gran[:i]) + 0.5 * layer_depth_gran[i]
        depth_m = midpoints_gran[i] * 0.0254
        aux_pos_z_gran[i] = np.argmin(np.abs(z - depth_m))

    strain_gran = MLE_strain[aux_pos_z_gran]
    # 湿度转换（体积%→重量%）
    beta_gran = 10 ** (-0.61119 - 0.017638 * gran_moisture[:-1] / gran_density[:-1])
    # MEPDG公式参数
    Co_gran = np.log(0.15 / 20)
    rho_gran = Co_gran / (1 - (10**9)**beta_gran)
    rho_gran = rho_gran ** (1 / beta_gran)
    rho_gran = 10**9 * rho_gran
    eoer_gran = 0.5 * (0.15 * np.exp(rho_gran**beta_gran) + 20 * np.exp((rho_gran * 10**-9)**beta_gran))

    # 塑性应变计算（稳定性修正）
    epl_gran = np.zeros(n_gran_layers)
    if epl_gran_prev[0] == -9999:
        axle_passes_gran = axle_passes
        epl_gran = 1.673 * strain_gran * eoer_gran * np.exp(-1 * ((rho_gran / axle_passes_gran)**beta_gran))
    else:
        for nn in range(n_gran_layers):
            if (epl_gran_prev[nn] / (1.673 * eoer_gran[nn] * np.abs(strain_gran[nn]))) < 1:
                Neq_gran = -np.log(epl_gran_prev[nn] / (1.673 * eoer_gran[nn] * np.abs(strain_gran[nn])))
                Neq_gran = Neq_gran ** (-1 / beta_gran[nn])
                Neq_gran = rho_gran[nn] * Neq_gran
                axle_passes_gran = axle_passes + Neq_gran
                epl_gran[nn] = 1.673 * strain_gran[nn] * eoer_gran[nn] * np.exp(-1 * ((rho_gran[nn] / axle_passes_gran)**beta_gran[nn]))
            else:
                epl_gran[nn] = epl_gran_prev[nn]

    # 车辙计算（英寸→m）
    aux_rut_gran = epl_gran * layer_depth_gran
    rut_depth_gran = 0.0254 * aux_rut_gran

    # ---------------------- 3. 子路基车辙计算 ----------------------
    strain_sg = MLE_strain[-2:]  # 子路基表层及15cm深处应变
    # 湿度转换
    beta_sg = 10 ** (-0.61119 - 0.017638 * (gran_moisture[-1] / gran_density[-1]))
    # MEPDG公式参数
    Co_sg = np.log(0.15 / 20)
    rho_sg = Co_sg / (1 - (10**9)**beta_sg)
    rho_sg = rho_sg ** (1 / beta_sg)
    rho_sg = 10**9 * rho_sg
    eoer_sg = 0.5 * (0.15 * np.exp(rho_sg**beta_sg) + 20 * np.exp((rho_sg * 10**-9)**beta_sg))

    # 塑性应变计算
    epl_sg = 0.0
    if epl_sg_prev == -9999:
        axle_passes_sg = axle_passes
        aux_rut_sg = 1.35 * strain_sg * eoer_sg * np.exp(-1 * ((rho_sg / axle_passes_sg)**beta_sg))
        # 计算kappa系数（避免log(0)）
        if aux_rut_sg[0] != 0:
            kappa_coeff = (1 / 6) * np.log(aux_rut_sg[0] / aux_rut_sg[1])
        else:
            kappa_coeff = 1.0
        epl_sg = aux_rut_sg[0]
        # 子路基车辙（积分计算）
        rut_depth_sg = epl_sg * (1 / kappa_coeff) * (1 - np.exp(-kappa_coeff * (layer_depth[-1] / 2.54)))
        rut_depth_sg = 0.0254 * rut_depth_sg  # 英寸→m
    else:
        if (epl_sg_prev / (1.35 * eoer_sg * strain_sg[0])) < 1:
            Neq_sg = -np.log((1/1.35) * np.abs(epl_sg_prev) / (eoer_sg * strain_sg[0]))
            Neq_sg = Neq_sg ** (-1 / beta_sg)
            Neq_sg = rho_sg * Neq_sg
            axle_passes_sg = axle_passes + Neq_sg
            aux_rut_sg = 1.35 * strain_sg * eoer_sg * np.exp(-1 * ((rho_sg / axle_passes_sg)**beta_sg))
            kappa_coeff = (1 / 6) * np.log(aux_rut_sg[0] / aux_rut_sg[1]) if aux_rut_sg[0] != 0 else 1.0
            epl_sg = aux_rut_sg[0]
            rut_depth_sg = epl_sg * (1 / kappa_coeff) * (1 - np.exp(-kappa_coeff * (layer_depth[-1] / 2.54)))
            rut_depth_sg = 0.0254 * rut_depth_sg
        else:
            epl_sg = epl_sg_prev
            kappa_coeff = 1.0
            rut_depth_sg = epl_sg * (1 / kappa_coeff) * (1 - np.exp(-kappa_coeff * (layer_depth[-1] / 2.54)))
            rut_depth_sg = 0.0254 * rut_depth_sg

    return rut_depth_hma, rut_depth_gran, rut_depth_sg, epl_hma, epl_gran, epl_sg
