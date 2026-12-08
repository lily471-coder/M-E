import numpy as np
from scipy.special import jv

# ============================================================
# 辅助函数
# ============================================================

def getZfromPaveDepth(paveDepth):
    """
    根据路面各层厚度（cm）生成计算点深度（m）
    """
    paveDepth = np.asarray(paveDepth).flatten()
    paveDepth = paveDepth[:-1]                     # 移除路基厚度
    z = 0.01 * np.cumsum(paveDepth)               # 层底深度（m）
    z = z - 0.002                                 # 略高于界面

    first_depth_original = z[0] if len(z) > 0 else 0.0
    midpoints = np.convolve(z, [0.5, 0.5], mode='valid')
    z = np.concatenate([z, midpoints])
    z = np.concatenate([[0.5 * first_depth_original], z])
    z = np.sort(z)
    z = np.concatenate([[0.005], z, [z[-1] + 0.01, z[-1] + 0.15]])
    return z


def getAuxEfromE(zShort, zLong, E):
    """
    将较短深度上的值分段常数扩展到较长深度
    """
    zShort = np.asarray(zShort)
    zLong = np.asarray(zLong)
    E = np.asarray(E)
    auxE = np.zeros_like(zLong, dtype=float)
    mask = zLong <= zShort[0]
    auxE[mask] = E[0]
    for i in range(1, len(zShort)):
        mask = (zLong <= zShort[i]) & (zLong > zShort[i-1])
        auxE[mask] = E[i]
    return auxE


def MLE_bc(m, H, E, nu):
    """
    多层弹性体系边界条件计算
    """
    H = np.asarray(H).flatten()[:, np.newaxis]
    E = np.asarray(E).flatten()[:, np.newaxis]
    nu = np.asarray(nu).flatten()[:, np.newaxis]

    nLayers = len(E)
    sumH = np.sum(H)
    H_ext = np.vstack([H, [[np.max(H) * 1e3]]])
    Lambda = np.cumsum(H_ext) / sumH
    Lambda = Lambda.flatten()

    L1 = Lambda[0]
    exp_mL1 = np.exp(-m * L1)
    LM1 = np.array([[exp_mL1, 1],
                    [exp_mL1, -1]])
    RM1 = np.array([[-(1 - 2*nu[0,0]) * exp_mL1, 1 - 2*nu[0,0]],
                    [2*nu[0,0] * exp_mL1, 2*nu[0,0]]])

    dLambda = np.diff(np.concatenate(([0], Lambda)))
    F = np.exp(-m * dLambda)
    R = (E[:-1,0] / E[1:,0]) * ((1 + nu[1:,0]) / (1 + nu[:-1,0]))

    n_interfaces = nLayers - 1
    LM = np.zeros((4, 4, n_interfaces))
    RM = np.zeros((4, 4, n_interfaces))
    InvLM = np.zeros((4, 4, n_interfaces))
    CM = np.zeros((4, 4, n_interfaces))

    for i in range(n_interfaces):
        L_i = Lambda[i]
        nu_i = nu[i,0]
        nu_ip1 = nu[i+1,0]
        F_i = F[i]
        F_ip1 = F[i+1]
        R_i = R[i]

        LM[:,:,i] = np.array([
            [1,  F_i, -(1 - 2*nu_i - m*L_i),   (1 - 2*nu_i + m*L_i)*F_i],
            [1, -F_i,  2*nu_i + m*L_i,         (2*nu_i - m*L_i)*F_i],
            [1,  F_i,  1 + m*L_i,             -(1 - m*L_i)*F_i],
            [1, -F_i, -(2 - 4*nu_i - m*L_i),  -(2 - 4*nu_i + m*L_i)*F_i]
        ])
        InvLM[:,:,i] = np.linalg.inv(LM[:,:,i])

        RM[:,:,i] = np.array([
            [F_ip1,          1,     -(1 - 2*nu_ip1 - m*L_i)*F_ip1,       1 - 2*nu_ip1 + m*L_i],
            [F_ip1,         -1,     (2*nu_ip1 + m*L_i)*F_ip1,            2*nu_ip1 - m*L_i],
            [R_i*F_ip1,     R_i,    (1 + m*L_i)*R_i*F_ip1,              -(1 - m*L_i)*R_i],
            [R_i*F_ip1,    -R_i,   -(2 - 4*nu_ip1 - m*L_i)*R_i*F_ip1,  -(2 - 4*nu_ip1 + m*L_i)*R_i]
        ])

        CM[:,:,i] = InvLM[:,:,i] @ RM[:,:,i]

    FM = CM[:,:,0]
    for i in range(1, n_interfaces):
        FM = FM @ CM[:,:,i]

    FM_sub = FM[:, [1, 3]]
    LM1_RM1 = np.hstack([LM1, RM1])
    M = LM1_RM1 @ FM_sub
    rhs = np.array([[1], [0]])
    BnDn = np.linalg.solve(M, rhs).flatten()

    A = np.zeros(nLayers)
    B = np.zeros(nLayers)
    C = np.zeros(nLayers)
    D = np.zeros(nLayers)
    B[-1] = BnDn[0]
    D[-1] = BnDn[1]

    for i in range(nLayers-2, -1, -1):
        BC = CM[:,:,i] @ np.array([A[i+1], B[i+1], C[i+1], D[i+1]])
        A[i] = BC[0]
        B[i] = BC[1]
        C[i] = BC[2]
        D[i] = BC[3]

    return A, B, C, D, RM, LM, CM, nLayers, F, dLambda, Lambda


def MLE_sigma(q, a, x, z, H, E, nu):
    """
    多层弹性体系应力计算 (sigmaZ, sigmaR, sigmaT)
    返回: sigmaZ, sigmaR, sigmaT 均为二维数组，形状 (len(z), len(x))
    """
    x = np.asarray(x).flatten()
    z = np.asarray(z).flatten()
    H = np.asarray(H).flatten()
    E = np.asarray(E).flatten()
    nu = np.asarray(nu).flatten()

    nLayers = len(E)
    sumH = np.sum(H)

    Lambda = np.concatenate(([0.0], np.cumsum(H) / sumH, [1e3]))
    L = z / sumH
    ro = x / sumH
    alpha = a / sumH

    ind = np.searchsorted(Lambda, L, side='right')
    layer_idx = ind - 1

    m_vec = np.arange(0, 50.5, 0.5)
    m_vec[0] = 1e-5
    m_vec = m_vec.reshape(-1, 1)

    n_m = len(m_vec)
    A = np.zeros((n_m, nLayers))
    B = np.zeros((n_m, nLayers))
    C = np.zeros((n_m, nLayers))
    D = np.zeros((n_m, nLayers))

    for i in range(n_m):
        a_i, b_i, c_i, d_i, _, _, _, _, _, _, _ = MLE_bc(m_vec[i, 0], H, E, nu)
        A[i, :] = a_i
        B[i, :] = b_i
        C[i, :] = c_i
        D[i, :] = d_i

    nz = len(z)
    nx = len(x)
    sigmaZ = np.zeros((nz, nx))
    sigmaR = np.zeros((nz, nx))
    sigmaT = np.zeros((nz, nx))

    for j in range(nx):
        ro_j = ro[j]
        m_ro = m_vec * ro_j
        J0 = jv(0, m_ro).flatten()
        J1 = jv(1, m_ro).flatten()

        for i in range(nz):
            L_i = L[i]
            lay = layer_idx[i]
            Lambda_low = Lambda[lay]
            Lambda_up = Lambda[lay + 1]

            A_m = A[:, lay]
            B_m = B[:, lay]
            C_m = C[:, lay]
            D_m = D[:, lay]
            nu_i = nu[lay]

            exp_up = np.exp(-m_vec.flatten() * (Lambda_up - L_i))
            exp_low = np.exp(-m_vec.flatten() * (L_i - Lambda_low))

            # sigmaZ
            term1_z = A_m - C_m * (1 - 2*nu_i - m_vec.flatten() * L_i) * exp_up
            term2_z = B_m + D_m * (1 - 2*nu_i + m_vec.flatten() * L_i) * exp_low
            Rs_z = -m_vec.flatten() * J0 * (term1_z + term2_z)
            Rs_z = -Rs_z

            # sigmaR
            if ro_j != 0:
                factor_r = m_vec.flatten() * J0 - (1.0 / ro_j) * J1
            else:
                factor_r = m_vec.flatten() * 0.5   # 极限情况，近似处理
            term1_r = A_m + C_m * (1 + m_vec.flatten() * L_i)
            term2_r = B_m - D_m * (1 - m_vec.flatten() * L_i)
            part1_r = factor_r * (term1_r * exp_up + term2_r * exp_low)
            part2_r = 2 * nu_i * m_vec.flatten() * J0 * (C_m * exp_up - D_m * exp_low)
            Rs_r = part1_r + part2_r
            Rs_r = -Rs_r

            # sigmaT
            if ro_j != 0:
                factor_t = (1.0 / ro_j) * J1
            else:
                factor_t = 0.0
            part1_t = factor_t * (term1_r * exp_up + term2_r * exp_low)
            part2_t = 2 * nu_i * m_vec.flatten() * J0 * (C_m * exp_up - D_m * exp_low)
            Rs_t = part1_t + part2_t
            Rs_t = -Rs_t

            if n_m > 1:
                m_mid = (m_vec[:-1] + m_vec[1:]) / 2.0
                Rs_z_mid = (Rs_z[:-1] + Rs_z[1:]) / 2.0
                Rs_r_mid = (Rs_r[:-1] + Rs_r[1:]) / 2.0
                Rs_t_mid = (Rs_t[:-1] + Rs_t[1:]) / 2.0
                J1_mid = jv(1, m_mid.flatten() * alpha)
                dm = np.diff(m_vec.flatten())
                integrand_z = Rs_z_mid / m_mid.flatten() * J1_mid * dm
                integrand_r = Rs_r_mid / m_mid.flatten() * J1_mid * dm
                integrand_t = Rs_t_mid / m_mid.flatten() * J1_mid * dm
                sigmaZ[i, j] = q * alpha * np.sum(integrand_z)
                sigmaR[i, j] = q * alpha * np.sum(integrand_r)
                sigmaT[i, j] = q * alpha * np.sum(integrand_t)
            else:
                sigmaZ[i, j] = q * alpha * Rs_z[0] / m_vec[0,0] * jv(1, m_vec[0,0]*alpha)
                sigmaR[i, j] = q * alpha * Rs_r[0] / m_vec[0,0] * jv(1, m_vec[0,0]*alpha)
                sigmaT[i, j] = q * alpha * Rs_t[0] / m_vec[0,0] * jv(1, m_vec[0,0]*alpha)

    return sigmaZ, sigmaR, sigmaT


# ============================================================
# 主脚本（路面力学响应计算）
# 注意：以下变量须在运行前定义：
#   paveDepths, termination, k,
#   axlesSingleLight, axlesSingle6, axlesSingle105,
#   axlesTandem10, axlesTandem14, axlesTandem18, axlesTridem,
#   axlesSingleLWeights, axlesSingle6Weights, axlesSingle10Weights,
#   axlesTandem10Weights, axlesTandem14Weights, axlesTandemWeights, axlesTridemWeights,
#   aSingleLight, aSingle6, aSingle105, aTandem10, aTandem14, aTandem18, aTridem,
#   EDynSingleLight, EDynSingle6, EDynSingle105,
#   EDynTandem10, EDynTandem14, EDynTandem18, EDynTridem,
#   HMAPoissonSingleLight, HMAPoissonSingle6, HMAPoissonSingle105,
#   HMAPoissonTandem10, HMAPoissonTandem14, HMAPoissonTandem18, HMAPoissonTridem,
#   MR, granPoiss, tandemAxleSep, dualWheelSep
# ============================================================

z = getZfromPaveDepth(paveDepths)

nrsL  = 4
nrs6  = 4
nrs10 = 6
nrTa10= 6
nrTa14= 15
nrTa18= 12
nrTr  = 18

# 只在第一个时间步初始化数组
if k == 1:
    # 单轴轻
    sigmaZsingleL = np.zeros((len(z), nrsL, len(axlesSingleLWeights), termination))
    sigmaXsingleL = np.zeros((len(z), nrsL, len(axlesSingleLWeights), termination))
    sigmaYsingleL = np.zeros((len(z), nrsL, len(axlesSingleLWeights), termination))
    tauXYsingleL  = np.zeros((len(z), nrsL, len(axlesSingleLWeights), termination))
    epsXsingleL   = np.zeros((len(z), nrsL, len(axlesSingleLWeights), termination))
    epsYsingleL   = np.zeros((len(z), nrsL, len(axlesSingleLWeights), termination))
    gmXYsingleL   = np.zeros((len(z), nrsL, len(axlesSingleLWeights), termination))
    epsHsingleL   = np.zeros((len(z), nrsL, len(axlesSingleLWeights), termination))
    epsZsingleL   = np.zeros((len(z), nrsL, len(axlesSingleLWeights), termination))

    # 单轴6吨
    sigmaZsingle6 = np.zeros((len(z), nrs6, len(axlesSingle6Weights), termination))
    sigmaXsingle6 = np.zeros((len(z), nrs6, len(axlesSingle6Weights), termination))
    sigmaYsingle6 = np.zeros((len(z), nrs6, len(axlesSingle6Weights), termination))
    tauXYsingle6  = np.zeros((len(z), nrs6, len(axlesSingle6Weights), termination))
    epsXsingle6   = np.zeros((len(z), nrs6, len(axlesSingle6Weights), termination))
    epsYsingle6   = np.zeros((len(z), nrs6, len(axlesSingle6Weights), termination))
    gmXYsingle6   = np.zeros((len(z), nrs6, len(axlesSingle6Weights), termination))
    epsHsingle6   = np.zeros((len(z), nrs6, len(axlesSingle6Weights), termination))
    epsZsingle6   = np.zeros((len(z), nrs6, len(axlesSingle6Weights), termination))

    # 单轴10吨
    sigmaZsingle10 = np.zeros((len(z), nrs10, len(axlesSingle10Weights), termination))
    sigmaXsingle10 = np.zeros((len(z), nrs10, len(axlesSingle10Weights), termination))
    sigmaYsingle10 = np.zeros((len(z), nrs10, len(axlesSingle10Weights), termination))
    tauXYsingle10  = np.zeros((len(z), nrs10, len(axlesSingle10Weights), termination))
    epsXsingle10   = np.zeros((len(z), nrs10, len(axlesSingle10Weights), termination))
    epsYsingle10   = np.zeros((len(z), nrs10, len(axlesSingle10Weights), termination))
    gmXYsingle10   = np.zeros((len(z), nrs10, len(axlesSingle10Weights), termination))
    epsHsingle10   = np.zeros((len(z), nrs10, len(axlesSingle10Weights), termination))
    epsZsingle10   = np.zeros((len(z), nrs10, len(axlesSingle10Weights), termination))

    # 双联轴10吨
    sigmaZtandem10 = np.zeros((len(z), nrTa10, len(axlesTandem10Weights), termination))
    sigmaXtandem10 = np.zeros((len(z), nrTa10, len(axlesTandem10Weights), termination))
    sigmaYtandem10 = np.zeros((len(z), nrTa10, len(axlesTandem10Weights), termination))
    tauXYtandem10  = np.zeros((len(z), nrTa10, len(axlesTandem10Weights), termination))
    epsXtandem10   = np.zeros((len(z), nrTa10, len(axlesTandem10Weights), termination))
    epsYtandem10   = np.zeros((len(z), nrTa10, len(axlesTandem10Weights), termination))
    gmXYtandem10   = np.zeros((len(z), nrTa10, len(axlesTandem10Weights), termination))
    epsHtandem10   = np.zeros((len(z), nrTa10, len(axlesTandem10Weights), termination))
    epsZtandem10   = np.zeros((len(z), nrTa10, len(axlesTandem10Weights), termination))

    # 双联轴14吨
    sigmaZtandem14 = np.zeros((len(z), nrTa14, len(axlesTandem14Weights), termination))
    sigmaXtandem14 = np.zeros((len(z), nrTa14, len(axlesTandem14Weights), termination))
    sigmaYtandem14 = np.zeros((len(z), nrTa14, len(axlesTandem14Weights), termination))
    tauXYtandem14  = np.zeros((len(z), nrTa14, len(axlesTandem14Weights), termination))
    epsXtandem14   = np.zeros((len(z), nrTa14, len(axlesTandem14Weights), termination))
    epsYtandem14   = np.zeros((len(z), nrTa14, len(axlesTandem14Weights), termination))
    gmXYtandem14   = np.zeros((len(z), nrTa14, len(axlesTandem14Weights), termination))
    epsHtandem14   = np.zeros((len(z), nrTa14, len(axlesTandem14Weights), termination))
    epsZtandem14   = np.zeros((len(z), nrTa14, len(axlesTandem14Weights), termination))

    # 双联轴18吨
    sigmaZtandem18 = np.zeros((len(z), nrTa18, len(axlesTandemWeights), termination))
    sigmaXtandem18 = np.zeros((len(z), nrTa18, len(axlesTandemWeights), termination))
    sigmaYtandem18 = np.zeros((len(z), nrTa18, len(axlesTandemWeights), termination))
    tauXYtandem18  = np.zeros((len(z), nrTa18, len(axlesTandemWeights), termination))
    epsXtandem18   = np.zeros((len(z), nrTa18, len(axlesTandemWeights), termination))
    epsYtandem18   = np.zeros((len(z), nrTa18, len(axlesTandemWeights), termination))
    gmXYtandem18   = np.zeros((len(z), nrTa18, len(axlesTandemWeights), termination))
    epsHtandem18   = np.zeros((len(z), nrTa18, len(axlesTandemWeights), termination))
    epsZtandem18   = np.zeros((len(z), nrTa18, len(axlesTandemWeights), termination))

    # 三联轴
    sigmaZtridem = np.zeros((len(z), nrTr, len(axlesTridemWeights), termination))
    sigmaXtridem = np.zeros((len(z), nrTr, len(axlesTridemWeights), termination))
    sigmaYtridem = np.zeros((len(z), nrTr, len(axlesTridemWeights), termination))
    tauXYtridem  = np.zeros((len(z), nrTr, len(axlesTridemWeights), termination))
    epsXtridem   = np.zeros((len(z), nrTr, len(axlesTridemWeights), termination))
    epsYtridem   = np.zeros((len(z), nrTr, len(axlesTridemWeights), termination))
    gmXYtridem   = np.zeros((len(z), nrTr, len(axlesTridemWeights), termination))
    epsHtridem   = np.zeros((len(z), nrTr, len(axlesTridemWeights), termination))
    epsZtridem   = np.zeros((len(z), nrTr, len(axlesTridemWeights), termination))

# ----------------------------------------------------------------------
# 1. 单轴轻
# ----------------------------------------------------------------------
nax = len(axlesSingleLWeights)
rSingleL = np.zeros((nax, nrsL))
auxE_HMA = EDynSingleLight[:, :, k-1]
auxv_HMA = HMAPoissonSingleLight[:, :, k-1]

layersE = MR[k-1, :][:, np.newaxis] * np.ones((1, nax))
layersE = np.vstack((auxE_HMA, layersE))
layersE = layersE / 145.04 * 1e6

layersv = granPoiss * np.ones((1, nax))
layersv = np.vstack((auxv_HMA, layersv))

for j in range(nax):
    aj = 0.01 * aSingleLight[j]
    qj = 0.5 * 9800 * axlesSingleLWeights[j] / (np.pi * aj**2)
    rSingleL[j, :] = [0.01, 0.5*aj, aj, aj+0.10]

    if axlesSingleLight[k-1, j] != 0:
        sigmaZ, sigmaR, sigmaT = MLE_sigma(qj, aj, rSingleL[j, :], z,
                                           0.01 * paveDepths[:-1],
                                           layersE[:, j], layersv[:, j])
        sigmaZsingleL[:, :, j, k-1] = sigmaZ
        sigmaXsingleL[:, :, j, k-1] = sigmaR   # 单轴时径向应力视为 σx
        sigmaYsingleL[:, :, j, k-1] = sigmaT   # 切向应力视为 σy

    auxE_z = getAuxEfromE(0.01 * np.cumsum(paveDepths), z, layersE[:, j])
    auxv_z = getAuxEfromE(0.01 * np.cumsum(paveDepths), z, layersv[:, j])
    auxE_z = auxE_z[:, np.newaxis] * np.ones((1, nrsL))
    auxv_z = auxv_z[:, np.newaxis] * np.ones((1, nrsL))

    epsXsingleL[:, :, j, k-1] = (1/auxE_z) * (sigmaXsingleL[:, :, j, k-1] -
                                auxv_z * (sigmaYsingleL[:, :, j, k-1] + sigmaZsingleL[:, :, j, k-1]))
    epsYsingleL[:, :, j, k-1] = (1/auxE_z) * (sigmaYsingleL[:, :, j, k-1] -
                                auxv_z * (sigmaXsingleL[:, :, j, k-1] + sigmaZsingleL[:, :, j, k-1]))
    epsZsingleL[:, :, j, k-1] = (1/auxE_z) * (sigmaZsingleL[:, :, j, k-1] -
                                auxv_z * (sigmaXsingleL[:, :, j, k-1] + sigmaYsingleL[:, :, j, k-1]))
    epsHsingleL[:, :, j, k-1] = 0.5 * (epsXsingleL[:, :, j, k-1] + epsYsingleL[:, :, j, k-1]) - \
                                0.5 * (epsXsingleL[:, :, j, k-1] - epsYsingleL[:, :, j, k-1])

# ----------------------------------------------------------------------
# 2. 单轴6吨
# ----------------------------------------------------------------------
nax = len(axlesSingle6Weights)
rSingle6 = np.zeros((nax, nrs6))
auxE_HMA = EDynSingle6[:, :, k-1]
auxv_HMA = HMAPoissonSingle6[:, :, k-1]

layersE = MR[k-1, :][:, np.newaxis] * np.ones((1, nax))
layersE = np.vstack((auxE_HMA, layersE))
layersE = layersE / 145.04 * 1e6

layersv = granPoiss * np.ones((1, nax))
layersv = np.vstack((auxv_HMA, layersv))

for j in range(nax):
    aj = 0.01 * aSingle6[j]
    qj = 0.5 * 9800 * axlesSingle6Weights[j] / (np.pi * aj**2)
    rSingle6[j, :] = [0.01, 0.5*aj, aj, aj+0.10]

    if axlesSingle6[k-1, j] != 0:
        sigmaZ, sigmaR, sigmaT = MLE_sigma(qj, aj, rSingle6[j, :], z,
                                           0.01 * paveDepths[:-1],
                                           layersE[:, j], layersv[:, j])
        sigmaZsingle6[:, :, j, k-1] = sigmaZ
        sigmaXsingle6[:, :, j, k-1] = sigmaR
        sigmaYsingle6[:, :, j, k-1] = sigmaT

    auxE_z = getAuxEfromE(0.01 * np.cumsum(paveDepths), z, layersE[:, j])
    auxv_z = getAuxEfromE(0.01 * np.cumsum(paveDepths), z, layersv[:, j])
    auxE_z = auxE_z[:, np.newaxis] * np.ones((1, nrs6))
    auxv_z = auxv_z[:, np.newaxis] * np.ones((1, nrs6))

    epsXsingle6[:, :, j, k-1] = (1/auxE_z) * (sigmaXsingle6[:, :, j, k-1] -
                                auxv_z * (sigmaYsingle6[:, :, j, k-1] + sigmaZsingle6[:, :, j, k-1]))
    epsYsingle6[:, :, j, k-1] = (1/auxE_z) * (sigmaYsingle6[:, :, j, k-1] -
                                auxv_z * (sigmaXsingle6[:, :, j, k-1] + sigmaZsingle6[:, :, j, k-1]))
    epsZsingle6[:, :, j, k-1] = (1/auxE_z) * (sigmaZsingle6[:, :, j, k-1] -
                                auxv_z * (sigmaXsingle6[:, :, j, k-1] + sigmaYsingle6[:, :, j, k-1]))
    epsHsingle6[:, :, j, k-1] = 0.5 * (epsXsingle6[:, :, j, k-1] + epsYsingle6[:, :, j, k-1]) - \
                                0.5 * (epsXsingle6[:, :, j, k-1] - epsYsingle6[:, :, j, k-1])

# ----------------------------------------------------------------------
# 3. 单轴10吨（双轮）
# ----------------------------------------------------------------------
nax = len(axlesSingle10Weights)
rSingle10 = np.zeros((nax, nrs10))
auxE_HMA = EDynSingle105[:, :, k-1]
auxv_HMA = HMAPoissonSingle105[:, :, k-1]

layersE = MR[k-1, :][:, np.newaxis] * np.ones((1, nax))
layersE = np.vstack((auxE_HMA, layersE))
layersE = layersE / 145.04 * 1e6

layersv = granPoiss * np.ones((1, nax))
layersv = np.vstack((auxv_HMA, layersv))

for j in range(nax):
    rSingle10[j, :] = np.arange(0, 6)
    aj = 0.01 * aSingle105[j]
    qj = 0.25 * 9800 * axlesSingle10Weights[j] / (np.pi * aj**2)

    auxR1 = np.array([0.5*dualWheelSep, 0.75*dualWheelSep - 0.5*aj,
                      dualWheelSep - aj, dualWheelSep,
                      dualWheelSep + aj, dualWheelSep + aj + 0.10])
    auxR2 = np.array([0.5*dualWheelSep, 0.25*dualWheelSep + 0.5*aj,
                      aj, 0.01, aj, aj+0.10])
    auxAlpha1 = np.zeros(6)
    auxAlpha2 = np.array([np.pi, np.pi, np.pi, 0, 0, 0])

    auxAlpha1 = np.ones((len(z), 1)) * auxAlpha1
    auxAlpha2 = np.ones((len(z), 1)) * auxAlpha2

    if axlesSingle105[k-1, j] != 0:
        sigmaZ1, sigmaR1, sigmaT1 = MLE_sigma(qj, aj, auxR1, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
        sigmaZ2, sigmaR2, sigmaT2 = MLE_sigma(qj, aj, auxR2, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
    else:
        sigmaZ1 = sigmaR1 = sigmaT1 = np.zeros((len(z), nrs10))
        sigmaZ2 = sigmaR2 = sigmaT2 = np.zeros((len(z), nrs10))

    sigmaZsingle10[:, :, j, k-1] = sigmaZ1 + sigmaZ2

    sigmaX1 = sigmaR1 * np.cos(auxAlpha1)**2 + sigmaT1 * np.sin(auxAlpha1)**2
    sigmaX2 = sigmaR2 * np.cos(auxAlpha2)**2 + sigmaT2 * np.sin(auxAlpha2)**2
    sigmaY1 = sigmaR1 * np.sin(auxAlpha1)**2 + sigmaT1 * np.cos(auxAlpha1)**2
    sigmaY2 = sigmaR2 * np.sin(auxAlpha2)**2 + sigmaT2 * np.cos(auxAlpha2)**2
    tauXY1 = (sigmaR1 - sigmaT1) * np.sin(auxAlpha1) * np.cos(auxAlpha1)
    tauXY2 = (sigmaR2 - sigmaT2) * np.sin(auxAlpha2) * np.cos(auxAlpha2)

    sigmaXsingle10[:, :, j, k-1] = sigmaX1 + sigmaX2
    sigmaYsingle10[:, :, j, k-1] = sigmaY1 + sigmaY2
    tauXYsingle10[:, :, j, k-1] = tauXY1 + tauXY2

    auxE_z = getAuxEfromE(0.01 * np.cumsum(paveDepths), z, layersE[:, j])
    auxv_z = getAuxEfromE(0.01 * np.cumsum(paveDepths), z, layersv[:, j])
    auxE_z = auxE_z[:, np.newaxis] * np.ones((1, nrs10))
    auxv_z = auxv_z[:, np.newaxis] * np.ones((1, nrs10))

    epsXsingle10[:, :, j, k-1] = (1/auxE_z) * (sigmaXsingle10[:, :, j, k-1] -
                                    auxv_z * (sigmaYsingle10[:, :, j, k-1] + sigmaZsingle10[:, :, j, k-1]))
    epsYsingle10[:, :, j, k-1] = (1/auxE_z) * (sigmaYsingle10[:, :, j, k-1] -
                                    auxv_z * (sigmaXsingle10[:, :, j, k-1] + sigmaZsingle10[:, :, j, k-1]))
    epsZsingle10[:, :, j, k-1] = (1/auxE_z) * (sigmaZsingle10[:, :, j, k-1] -
                                    auxv_z * (sigmaXsingle10[:, :, j, k-1] + sigmaYsingle10[:, :, j, k-1]))
    gmXYsingle10[:, :, j, k-1] = (2/auxE_z) * (1+auxv_z) * tauXYsingle10[:, :, j, k-1]
    epsHsingle10[:, :, j, k-1] = 0.5 * (epsXsingle10[:, :, j, k-1] + epsYsingle10[:, :, j, k-1]) - \
                                 np.sqrt(0.25 * (epsXsingle10[:, :, j, k-1] - epsYsingle10[:, :, j, k-1])**2 +
                                         gmXYsingle10[:, :, j, k-1]**2)

# ----------------------------------------------------------------------
# 4. 双联轴10吨
# ----------------------------------------------------------------------
nax = len(axlesTandem10Weights)
rTandem10 = np.zeros((nax, nrTa10))
auxE_HMA = EDynTandem10[:, :, k-1]
auxv_HMA = HMAPoissonTandem10[:, :, k-1]

layersE = MR[k-1, :][:, np.newaxis] * np.ones((1, nax))
layersE = np.vstack((auxE_HMA, layersE))
layersE = layersE / 145.04 * 1e6

layersv = granPoiss * np.ones((1, nax))
layersv = np.vstack((auxv_HMA, layersv))

for j in range(nax):
    rTandem10[j, :] = np.arange(0, 6)
    aj = 0.01 * aTandem10[j]
    qj = 0.25 * 9800 * axlesTandem10Weights[j] / (np.pi * aj**2)

    auxR1 = np.array([0.5*tandemAxleSep,
                      np.sqrt((0.5*tandemAxleSep)**2 + aj**2),
                      np.sqrt((0.5*tandemAxleSep)**2 + (aj+0.10)**2),
                      tandemAxleSep,
                      np.sqrt(tandemAxleSep**2 + aj**2),
                      np.sqrt(tandemAxleSep**2 + (aj+0.10)**2)])
    auxR2 = np.array([0.5*tandemAxleSep,
                      np.sqrt((0.5*tandemAxleSep)**2 + aj**2),
                      np.sqrt((0.5*tandemAxleSep)**2 + (aj+0.10)**2),
                      0.01, aj, aj+0.10])
    auxAlpha1 = np.array([0.5*np.pi, np.arctan(tandemAxleSep/(2*aj)),
                          np.arctan(tandemAxleSep/(2*aj+0.2)),
                          0.5*np.pi, np.arctan(tandemAxleSep/aj),
                          np.arctan(tandemAxleSep/(aj+0.10))])
    auxAlpha2 = np.array([-0.5*np.pi, np.arctan(-tandemAxleSep/(2*aj)),
                          np.arctan(-tandemAxleSep/(2*aj+0.2)), 0, 0, 0])

    auxAlpha1 = np.ones((len(z), 1)) * auxAlpha1
    auxAlpha2 = np.ones((len(z), 1)) * auxAlpha2

    if axlesTandem10[k-1, j] != 0:
        sigmaZ1, sigmaR1, sigmaT1 = MLE_sigma(qj, aj, auxR1, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
        sigmaZ2, sigmaR2, sigmaT2 = MLE_sigma(qj, aj, auxR2, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
    else:
        sigmaZ1 = sigmaR1 = sigmaT1 = np.zeros((len(z), nrTa10))
        sigmaZ2 = sigmaR2 = sigmaT2 = np.zeros((len(z), nrTa10))

    sigmaZtandem10[:, :, j, k-1] = sigmaZ1 + sigmaZ2

    sigmaX1 = sigmaR1 * np.cos(auxAlpha1)**2 + sigmaT1 * np.sin(auxAlpha1)**2
    sigmaX2 = sigmaR2 * np.cos(auxAlpha2)**2 + sigmaT2 * np.sin(auxAlpha2)**2
    sigmaY1 = sigmaR1 * np.sin(auxAlpha1)**2 + sigmaT1 * np.cos(auxAlpha1)**2
    sigmaY2 = sigmaR2 * np.sin(auxAlpha2)**2 + sigmaT2 * np.cos(auxAlpha2)**2
    tauXY1 = (sigmaR1 - sigmaT1) * np.sin(auxAlpha1) * np.cos(auxAlpha1)
    tauXY2 = (sigmaR2 - sigmaT2) * np.sin(auxAlpha2) * np.cos(auxAlpha2)

    sigmaXtandem10[:, :, j, k-1] = sigmaX1 + sigmaX2
    sigmaYtandem10[:, :, j, k-1] = sigmaY1 + sigmaY2
    tauXYtandem10[:, :, j, k-1] = tauXY1 + tauXY2

    auxE_z = getAuxEfromE(0.01 * np.cumsum(paveDepths), z, layersE[:, j])
    auxv_z = getAuxEfromE(0.01 * np.cumsum(paveDepths), z, layersv[:, j])
    auxE_z = auxE_z[:, np.newaxis] * np.ones((1, nrTa10))
    auxv_z = auxv_z[:, np.newaxis] * np.ones((1, nrTa10))

    epsXtandem10[:, :, j, k-1] = (1/auxE_z) * (sigmaXtandem10[:, :, j, k-1] -
                                    auxv_z * (sigmaYtandem10[:, :, j, k-1] + sigmaZtandem10[:, :, j, k-1]))
    epsYtandem10[:, :, j, k-1] = (1/auxE_z) * (sigmaYtandem10[:, :, j, k-1] -
                                    auxv_z * (sigmaXtandem10[:, :, j, k-1] + sigmaZtandem10[:, :, j, k-1]))
    epsZtandem10[:, :, j, k-1] = (1/auxE_z) * (sigmaZtandem10[:, :, j, k-1] -
                                    auxv_z * (sigmaXtandem10[:, :, j, k-1] + sigmaYtandem10[:, :, j, k-1]))
    gmXYtandem10[:, :, j, k-1] = (2/auxE_z) * (1+auxv_z) * tauXYtandem10[:, :, j, k-1]
    epsHtandem10[:, :, j, k-1] = 0.5 * (epsXtandem10[:, :, j, k-1] + epsYtandem10[:, :, j, k-1]) - \
                                 np.sqrt(0.25 * (epsXtandem10[:, :, j, k-1] - epsYtandem10[:, :, j, k-1])**2 +
                                         gmXYtandem10[:, :, j, k-1]**2)

# ----------------------------------------------------------------------
# 5. 双联轴14吨
# ----------------------------------------------------------------------
nax = len(axlesTandem14Weights)
rTandem14 = np.zeros((nax, nrTa14))
auxE_HMA = EDynTandem14[:, :, k-1]
auxv_HMA = HMAPoissonTandem14[:, :, k-1]

layersE = MR[k-1, :][:, np.newaxis] * np.ones((1, nax))
layersE = np.vstack((auxE_HMA, layersE))
layersE = layersE / 145.04 * 1e6

layersv = granPoiss * np.ones((1, nax))
layersv = np.vstack((auxv_HMA, layersv))

for j in range(nax):
    rTandem14[j, :] = np.arange(0, 15)
    aj = 0.01 * aTandem14[j]
    qj = (1/6) * 9800 * axlesTandem14Weights[j] / (np.pi * aj**2)

    auxR1 = np.array([
        0.01, aj, 0.25*dualWheelSep+0.5*aj, 0.5*dualWheelSep,
        0.75*dualWheelSep-0.5*aj, dualWheelSep-aj, dualWheelSep,
        dualWheelSep+aj, dualWheelSep+aj+0.10,
        0.5*tandemAxleSep,
        np.sqrt((0.5*tandemAxleSep)**2 + aj**2),
        np.sqrt((0.5*tandemAxleSep)**2 + (0.5*dualWheelSep)**2),
        tandemAxleSep,
        np.sqrt(aj**2 + tandemAxleSep**2),
        np.sqrt(tandemAxleSep**2 + (aj+0.10)**2)
    ])
    auxR2 = np.array([
        dualWheelSep, dualWheelSep-aj, 0.75*dualWheelSep-0.5*aj,
        0.5*dualWheelSep, 0.25*dualWheelSep+0.01*0.5*aTandem14[j],
        aj, 0.01, aj, aj+0.10,
        np.sqrt(dualWheelSep**2 + (0.5*tandemAxleSep)**2),
        np.sqrt((0.5*tandemAxleSep)**2 + (dualWheelSep-aj)**2),
        np.sqrt((0.5*tandemAxleSep)**2 + (0.5*dualWheelSep)**2),
        np.sqrt(tandemAxleSep**2 + dualWheelSep**2),
        np.sqrt(tandemAxleSep**2 + (dualWheelSep-aj)**2),
        np.sqrt(tandemAxleSep**2 + (dualWheelSep-aj-0.10)**2)
    ])
    auxR3 = np.array([
        tandemAxleSep,
        np.sqrt(tandemAxleSep**2 + aj**2),
        np.sqrt(tandemAxleSep**2 + (0.25*dualWheelSep+0.5*aj)**2),
        np.sqrt(tandemAxleSep**2 + (0.5*dualWheelSep)**2),
        np.sqrt(tandemAxleSep**2 + (0.75*dualWheelSep-0.5*aj)**2),
        np.sqrt(tandemAxleSep**2 + (dualWheelSep-aj)**2),
        np.sqrt(tandemAxleSep**2 + dualWheelSep**2),
        np.sqrt(tandemAxleSep**2 + (dualWheelSep+aj)**2),
        np.sqrt(tandemAxleSep**2 + (dualWheelSep+aj+0.10)**2),
        0.5*tandemAxleSep,
        np.sqrt(aj**2 + (0.5*tandemAxleSep)**2),
        np.sqrt((0.5*tandemAxleSep)**2 + (0.5*dualWheelSep)**2),
        0.01, aj, aj+0.10
    ])

    auxAlpha1 = np.array([
        0, 0, 0, 0, 0, 0, 0, 0, 0,
        0.5*np.pi, np.arctan(tandemAxleSep/(2*aj)),
        np.arctan(tandemAxleSep/dualWheelSep),
        0.5*np.pi, np.arctan(tandemAxleSep/aj),
        np.arctan(2*tandemAxleSep/dualWheelSep)
    ])
    auxAlpha2 = np.array([
        np.pi, np.pi, np.pi, np.pi, np.pi, np.pi, 0, 0, 0,
        np.pi - np.arctan(0.5*tandemAxleSep/dualWheelSep),
        np.pi - np.arctan(0.5*tandemAxleSep/(dualWheelSep-aj)),
        np.pi - np.arctan(tandemAxleSep/dualWheelSep),
        np.pi - np.arctan(tandemAxleSep/dualWheelSep),
        np.pi - np.arctan(tandemAxleSep/(dualWheelSep-aj)),
        np.pi - np.arctan(2*tandemAxleSep/dualWheelSep)
    ])
    auxAlpha3 = np.array([
        -np.pi/2, np.arctan(-tandemAxleSep/auxR1[1]),
        np.arctan(-tandemAxleSep/auxR1[2]), np.arctan(-tandemAxleSep/auxR1[3]),
        np.arctan(-tandemAxleSep/auxR1[4]), np.arctan(-tandemAxleSep/auxR1[5]),
        np.arctan(-tandemAxleSep/auxR1[6]), np.arctan(-tandemAxleSep/auxR1[7]),
        np.arctan(-tandemAxleSep/auxR1[8]), -np.pi/2,
        np.arctan(-0.5*tandemAxleSep/aj),
        np.arctan(-tandemAxleSep/dualWheelSep),
        0, 0, 0
    ])

    auxAlpha1 = np.ones((len(z), 1)) * auxAlpha1
    auxAlpha2 = np.ones((len(z), 1)) * auxAlpha2
    auxAlpha3 = np.ones((len(z), 1)) * auxAlpha3

    if axlesTandem14[k-1, j] != 0:
        sigmaZ1, sigmaR1, sigmaT1 = MLE_sigma(qj, aj, auxR1, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
        sigmaZ2, sigmaR2, sigmaT2 = MLE_sigma(qj, aj, auxR2, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
        sigmaZ3, sigmaR3, sigmaT3 = MLE_sigma(qj, aj, auxR3, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
    else:
        sigmaZ1 = sigmaR1 = sigmaT1 = np.zeros((len(z), nrTa14))
        sigmaZ2 = sigmaR2 = sigmaT2 = np.zeros((len(z), nrTa14))
        sigmaZ3 = sigmaR3 = sigmaT3 = np.zeros((len(z), nrTa14))

    sigmaZtandem14[:, :, j, k-1] = sigmaZ1 + sigmaZ2 + sigmaZ3

    sigmaX1 = sigmaR1 * np.cos(auxAlpha1)**2 + sigmaT1 * np.sin(auxAlpha1)**2
    sigmaX2 = sigmaR2 * np.cos(auxAlpha2)**2 + sigmaT2 * np.sin(auxAlpha2)**2
    sigmaX3 = sigmaR3 * np.cos(auxAlpha3)**2 + sigmaT3 * np.sin(auxAlpha3)**2
    sigmaY1 = sigmaR1 * np.sin(auxAlpha1)**2 + sigmaT1 * np.cos(auxAlpha1)**2
    sigmaY2 = sigmaR2 * np.sin(auxAlpha2)**2 + sigmaT2 * np.cos(auxAlpha2)**2
    sigmaY3 = sigmaR3 * np.sin(auxAlpha3)**2 + sigmaT3 * np.cos(auxAlpha3)**2
    tauXY1 = (sigmaR1 - sigmaT1) * np.sin(auxAlpha1) * np.cos(auxAlpha1)
    tauXY2 = (sigmaR2 - sigmaT2) * np.sin(auxAlpha2) * np.cos(auxAlpha2)
    tauXY3 = (sigmaR3 - sigmaT3) * np.sin(auxAlpha3) * np.cos(auxAlpha3)

    sigmaXtandem14[:, :, j, k-1] = sigmaX1 + sigmaX2 + sigmaX3
    sigmaYtandem14[:, :, j, k-1] = sigmaY1 + sigmaY2 + sigmaY3
    tauXYtandem14[:, :, j, k-1] = tauXY1 + tauXY2 + tauXY3

    auxE_z = getAuxEfromE(0.01 * np.cumsum(paveDepths), z, layersE[:, j])
    auxv_z = getAuxEfromE(0.01 * np.cumsum(paveDepths), z, layersv[:, j])
    auxE_z = auxE_z[:, np.newaxis] * np.ones((1, nrTa14))
    auxv_z = auxv_z[:, np.newaxis] * np.ones((1, nrTa14))

    epsXtandem14[:, :, j, k-1] = (1/auxE_z) * (sigmaXtandem14[:, :, j, k-1] -
                                    auxv_z * (sigmaYtandem14[:, :, j, k-1] + sigmaZtandem14[:, :, j, k-1]))
    epsYtandem14[:, :, j, k-1] = (1/auxE_z) * (sigmaYtandem14[:, :, j, k-1] -
                                    auxv_z * (sigmaXtandem14[:, :, j, k-1] + sigmaZtandem14[:, :, j, k-1]))
    epsZtandem14[:, :, j, k-1] = (1/auxE_z) * (sigmaZtandem14[:, :, j, k-1] -
                                    auxv_z * (sigmaXtandem14[:, :, j, k-1] + sigmaYtandem14[:, :, j, k-1]))
    gmXYtandem14[:, :, j, k-1] = (2/auxE_z) * (1+auxv_z) * tauXYtandem14[:, :, j, k-1]
    epsHtandem14[:, :, j, k-1] = 0.5 * (epsXtandem14[:, :, j, k-1] + epsYtandem14[:, :, j, k-1]) - \
                                 np.sqrt(0.25 * (epsXtandem14[:, :, j, k-1] - epsYtandem14[:, :, j, k-1])**2 +
                                         gmXYtandem14[:, :, j, k-1]**2)

# ----------------------------------------------------------------------
# 6. 双联轴18吨
# ----------------------------------------------------------------------
nax = len(axlesTandemWeights)
rTandem18 = np.zeros((nax, nrTa18))
auxE_HMA = EDynTandem18[:, :, k-1]
auxv_HMA = HMAPoissonTandem18[:, :, k-1]

layersE = MR[k-1, :][:, np.newaxis] * np.ones((1, nax))
layersE = np.vstack((auxE_HMA, layersE))
layersE = layersE / 145.04 * 1e6

layersv = granPoiss * np.ones((1, nax))
layersv = np.vstack((auxv_HMA, layersv))

for j in range(nax):
    rTandem18[j, :] = np.arange(0, 12)
    aj = 0.01 * aTandem18[j]
    qj = (1/8) * 9800 * axlesTandemWeights[j] / (np.pi * aj**2)

    auxR1 = np.array([
        np.sqrt((0.5*dualWheelSep)**2 + (0.5*tandemAxleSep)**2),
        np.sqrt((0.5*dualWheelSep)**2 + (0.75*tandemAxleSep - 0.5*aj)**2),
        np.sqrt((0.5*dualWheelSep)**2 + (tandemAxleSep - aj)**2),
        np.sqrt((0.5*dualWheelSep)**2 + tandemAxleSep**2),
        np.sqrt((0.5*dualWheelSep)**2 + (tandemAxleSep + aj)**2),
        np.sqrt((0.5*dualWheelSep)**2 + (tandemAxleSep + aj + 0.10)**2),
        np.sqrt(tandemAxleSep**2 + (0.5*dualWheelSep)**2),
        np.sqrt(tandemAxleSep**2 + (-0.5*aj + 0.75*dualWheelSep)**2),
        np.sqrt(tandemAxleSep**2 + (dualWheelSep - aj)**2),
        np.sqrt(tandemAxleSep**2 + dualWheelSep**2),
        np.sqrt(tandemAxleSep**2 + (dualWheelSep + aj)**2),
        np.sqrt(tandemAxleSep**2 + (dualWheelSep + aj + 0.1)**2)
    ])
    auxR2 = np.array([
        np.sqrt((0.5*dualWheelSep)**2 + (0.5*tandemAxleSep)**2),
        np.sqrt((0.5*dualWheelSep)**2 + (0.25*tandemAxleSep + 0.5*aj)**2),
        np.sqrt((0.5*dualWheelSep)**2 + aj**2),
        0.5*dualWheelSep,
        np.sqrt((0.5*dualWheelSep)**2 + aj**2),
        np.sqrt((0.5*dualWheelSep)**2 + (aj+0.10)**2),
        np.sqrt(tandemAxleSep**2 + (0.5*dualWheelSep)**2),
        np.sqrt(tandemAxleSep**2 + (0.5*aj + 0.25*dualWheelSep)**2),
        np.sqrt(tandemAxleSep**2 + aj**2),
        tandemAxleSep,
        np.sqrt(tandemAxleSep**2 + aj**2),
        np.sqrt(tandemAxleSep**2 + (aj+0.1)**2)
    ])
    auxR3 = np.array([
        auxR1[0], auxR1[1], auxR1[2], auxR1[3], auxR1[4], auxR1[5],
        dualWheelSep/2, 0.75*dualWheelSep - 0.5*aj,
        dualWheelSep - aj, dualWheelSep,
        dualWheelSep + aj, dualWheelSep + aj + 0.10
    ])
    auxR4 = np.array([
        auxR2[0], auxR2[1], auxR2[2], auxR2[3], auxR2[4], auxR2[5],
        dualWheelSep/2, 0.25*dualWheelSep + 0.5*aj,
        aj, 0.01, aj, aj+0.10
    ])

    auxAlpha1 = np.array([
        np.arctan(tandemAxleSep/dualWheelSep),
        np.arctan(tandemAxleSep/(3*dualWheelSep/2 - aj)),
        np.arctan(0.5*tandemAxleSep/(dualWheelSep - aj)),
        np.arctan(0.5*tandemAxleSep/dualWheelSep),
        np.arctan(0.5*tandemAxleSep/(dualWheelSep + aj)),
        np.arctan(0.5*tandemAxleSep/(dualWheelSep + aj + 0.10)),
        np.arctan(2*tandemAxleSep/dualWheelSep),
        np.arctan(tandemAxleSep/(0.75*dualWheelSep - 0.5*aj)),
        np.arctan(tandemAxleSep/(dualWheelSep - aj)),
        np.arctan(tandemAxleSep/dualWheelSep),
        np.arctan(tandemAxleSep/(dualWheelSep + aj)),
        np.arctan(tandemAxleSep/(dualWheelSep + aj + 0.10))
    ])
    auxAlpha2 = np.array([
        np.pi - np.arctan(tandemAxleSep/dualWheelSep),
        np.pi - np.arctan(tandemAxleSep/(aj + 0.5*dualWheelSep)),
        np.pi - np.arctan(0.5*tandemAxleSep/aj),
        0.5*np.pi,
        np.arctan(0.5*tandemAxleSep/aj),
        np.arctan(0.5*tandemAxleSep/(0.10 + aj)),
        np.pi - np.arctan(2*tandemAxleSep/dualWheelSep),
        np.pi - np.arctan(tandemAxleSep/(0.25*dualWheelSep + 0.5*aj)),
        np.pi - np.arctan(tandemAxleSep/aj),
        np.pi/2,
        np.arctan(tandemAxleSep/aj),
        np.arctan(tandemAxleSep/(0.10 + aj))
    ])
    auxAlpha3 = np.array([
        np.arctan(-tandemAxleSep/dualWheelSep),
        np.arctan(-tandemAxleSep/(3*dualWheelSep/2 - aj)),
        np.arctan(-0.5*tandemAxleSep/(dualWheelSep - aj)),
        np.arctan(-0.5*tandemAxleSep/dualWheelSep),
        np.arctan(-0.5*tandemAxleSep/(dualWheelSep + aj)),
        np.arctan(-0.5*tandemAxleSep/(dualWheelSep + aj + 0.10)),
        0, 0, 0, 0, 0, 0
    ])
    auxAlpha4 = np.array([
        np.pi + np.arctan(tandemAxleSep/dualWheelSep),
        np.pi + np.arctan(tandemAxleSep/(aj + 0.5*dualWheelSep)),
        np.pi + np.arctan(0.5*tandemAxleSep/aj),
        -0.5*np.pi,
        np.arctan(-0.5*tandemAxleSep/aj),
        np.arctan(-0.5*tandemAxleSep/(0.10 + aj)),
        np.pi, np.pi, np.pi, 0, 0, 0
    ])

    auxAlpha1 = np.ones((len(z), 1)) * auxAlpha1
    auxAlpha2 = np.ones((len(z), 1)) * auxAlpha2
    auxAlpha3 = np.ones((len(z), 1)) * auxAlpha3
    auxAlpha4 = np.ones((len(z), 1)) * auxAlpha4

    if axlesTandem18[k-1, j] != 0:
        sigmaZ1, sigmaR1, sigmaT1 = MLE_sigma(qj, aj, auxR1, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
        sigmaZ2, sigmaR2, sigmaT2 = MLE_sigma(qj, aj, auxR2, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
        sigmaZ3, sigmaR3, sigmaT3 = MLE_sigma(qj, aj, auxR3, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
        sigmaZ4, sigmaR4, sigmaT4 = MLE_sigma(qj, aj, auxR4, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
    else:
        sigmaZ1 = sigmaR1 = sigmaT1 = np.zeros((len(z), nrTa18))
        sigmaZ2 = sigmaR2 = sigmaT2 = np.zeros((len(z), nrTa18))
        sigmaZ3 = sigmaR3 = sigmaT3 = np.zeros((len(z), nrTa18))
        sigmaZ4 = sigmaR4 = sigmaT4 = np.zeros((len(z), nrTa18))

    sigmaZtandem18[:, :, j, k-1] = sigmaZ1 + sigmaZ2 + sigmaZ3 + sigmaZ4

    sigmaX1 = sigmaR1 * np.cos(auxAlpha1)**2 + sigmaT1 * np.sin(auxAlpha1)**2
    sigmaX2 = sigmaR2 * np.cos(auxAlpha2)**2 + sigmaT2 * np.sin(auxAlpha2)**2
    sigmaX3 = sigmaR3 * np.cos(auxAlpha3)**2 + sigmaT3 * np.sin(auxAlpha3)**2
    sigmaX4 = sigmaR4 * np.cos(auxAlpha4)**2 + sigmaT4 * np.sin(auxAlpha4)**2
    sigmaY1 = sigmaR1 * np.sin(auxAlpha1)**2 + sigmaT1 * np.cos(auxAlpha1)**2
    sigmaY2 = sigmaR2 * np.sin(auxAlpha2)**2 + sigmaT2 * np.cos(auxAlpha2)**2
    sigmaY3 = sigmaR3 * np.sin(auxAlpha3)**2 + sigmaT3 * np.cos(auxAlpha3)**2
    sigmaY4 = sigmaR4 * np.sin(auxAlpha4)**2 + sigmaT4 * np.cos(auxAlpha4)**2
    tauXY1 = (sigmaR1 - sigmaT1) * np.sin(auxAlpha1) * np.cos(auxAlpha1)
    tauXY2 = (sigmaR2 - sigmaT2) * np.sin(auxAlpha2) * np.cos(auxAlpha2)
    tauXY3 = (sigmaR3 - sigmaT3) * np.sin(auxAlpha3) * np.cos(auxAlpha3)
    tauXY4 = (sigmaR4 - sigmaT4) * np.sin(auxAlpha4) * np.cos(auxAlpha4)

    sigmaXtandem18[:, :, j, k-1] = sigmaX1 + sigmaX2 + sigmaX3 + sigmaX4
    sigmaYtandem18[:, :, j, k-1] = sigmaY1 + sigmaY2 + sigmaY3 + sigmaY4
    tauXYtandem18[:, :, j, k-1] = tauXY1 + tauXY2 + tauXY3 + tauXY4

    auxE_z = getAuxEfromE(0.01 * np.cumsum(paveDepths), z, layersE[:, j])
    auxv_z = getAuxEfromE(0.01 * np.cumsum(paveDepths), z, layersv[:, j])
    auxE_z = auxE_z[:, np.newaxis] * np.ones((1, nrTa18))
    auxv_z = auxv_z[:, np.newaxis] * np.ones((1, nrTa18))

    epsXtandem18[:, :, j, k-1] = (1/auxE_z) * (sigmaXtandem18[:, :, j, k-1] -
                                    auxv_z * (sigmaYtandem18[:, :, j, k-1] + sigmaZtandem18[:, :, j, k-1]))
    epsYtandem18[:, :, j, k-1] = (1/auxE_z) * (sigmaYtandem18[:, :, j, k-1] -
                                    auxv_z * (sigmaXtandem18[:, :, j, k-1] + sigmaZtandem18[:, :, j, k-1]))
    epsZtandem18[:, :, j, k-1] = (1/auxE_z) * (sigmaZtandem18[:, :, j, k-1] -
                                    auxv_z * (sigmaXtandem18[:, :, j, k-1] + sigmaYtandem18[:, :, j, k-1]))
    gmXYtandem18[:, :, j, k-1] = (2/auxE_z) * (1+auxv_z) * tauXYtandem18[:, :, j, k-1]
    epsHtandem18[:, :, j, k-1] = 0.5 * (epsXtandem18[:, :, j, k-1] + epsYtandem18[:, :, j, k-1]) - \
                                 np.sqrt(0.25 * (epsXtandem18[:, :, j, k-1] - epsYtandem18[:, :, j, k-1])**2 +
                                         gmXYtandem18[:, :, j, k-1]**2)

# ----------------------------------------------------------------------
# 7. 三联轴
# ----------------------------------------------------------------------
nax = len(axlesTridemWeights)
rTridem = np.zeros((nax, nrTr))
auxE_HMA = EDynTridem[:, :, k-1]
auxv_HMA = HMAPoissonTridem[:, :, k-1]

layersE = MR[k-1, :][:, np.newaxis] * np.ones((1, nax))
layersE = np.vstack((auxE_HMA, layersE))
layersE = layersE / 145.04 * 1e6

layersv = granPoiss * np.ones((1, nax))
layersv = np.vstack((auxv_HMA, layersv))

for j in range(nax):
    rTridem[j, :] = np.arange(0, 18)
    aj = 0.01 * aTridem[j]
    qj = (1/12) * 9800 * axlesTridemWeights[j] / (np.pi * aj**2)

    # 距离向量定义（共6组）
    auxR1 = np.array([
        np.sqrt(tandemAxleSep**2 + (0.5*dualWheelSep)**2),
        np.sqrt(tandemAxleSep**2 + (0.75*dualWheelSep - 0.5*aj)**2),
        np.sqrt(tandemAxleSep**2 + (dualWheelSep - aj)**2),
        np.sqrt(tandemAxleSep**2 + dualWheelSep**2),
        np.sqrt(tandemAxleSep**2 + (dualWheelSep + aj)**2),
        np.sqrt(tandemAxleSep**2 + (dualWheelSep + aj + 0.10)**2),
        np.sqrt((1.5*tandemAxleSep)**2 + (0.5*dualWheelSep)**2),
        np.sqrt((1.5*tandemAxleSep)**2 + (0.75*dualWheelSep - 0.5*aj)**2),
        np.sqrt((1.5*tandemAxleSep)**2 + (dualWheelSep - aj)**2),
        np.sqrt((1.5*tandemAxleSep)**2 + dualWheelSep**2),
        np.sqrt((1.5*tandemAxleSep)**2 + (dualWheelSep + aj)**2),
        np.sqrt((1.5*tandemAxleSep)**2 + (dualWheelSep + aj + 0.10)**2),
        np.sqrt((2*tandemAxleSep)**2 + (0.5*dualWheelSep)**2),
        np.sqrt((2*tandemAxleSep)**2 + (0.75*dualWheelSep - 0.5*aj)**2),
        np.sqrt((2*tandemAxleSep)**2 + (dualWheelSep - aj)**2),
        np.sqrt((2*tandemAxleSep)**2 + dualWheelSep**2),
        np.sqrt((2*tandemAxleSep)**2 + (dualWheelSep + aj)**2),
        np.sqrt((2*tandemAxleSep)**2 + (dualWheelSep + aj + 0.10)**2)
    ])
    auxR2 = np.array([
        np.sqrt(tandemAxleSep**2 + (0.5*dualWheelSep)**2),
        np.sqrt(tandemAxleSep**2 + (0.25*dualWheelSep + 0.5*aj)**2),
        np.sqrt(tandemAxleSep**2 + aj**2),
        tandemAxleSep,
        np.sqrt(tandemAxleSep**2 + aj**2),
        np.sqrt(tandemAxleSep**2 + (aj+0.10)**2),
        np.sqrt((1.5*tandemAxleSep)**2 + (0.5*dualWheelSep)**2),
        np.sqrt((1.5*tandemAxleSep)**2 + (0.25*dualWheelSep + 0.5*aj)**2),
        np.sqrt((1.5*tandemAxleSep)**2 + aj**2),
        1.5*tandemAxleSep,
        np.sqrt((1.5*tandemAxleSep)**2 + aj**2),
        np.sqrt((1.5*tandemAxleSep)**2 + (aj+0.10)**2),
        np.sqrt((2*tandemAxleSep)**2 + (0.5*dualWheelSep)**2),
        np.sqrt((2*tandemAxleSep)**2 + (0.25*dualWheelSep + 0.5*aj)**2),
        np.sqrt((2*tandemAxleSep)**2 + aj**2),
        2*tandemAxleSep,
        np.sqrt((2*tandemAxleSep)**2 + aj**2),
        np.sqrt((2*tandemAxleSep)**2 + (aj+0.10)**2)
    ])
    auxR3 = np.array([
        0.5*dualWheelSep, 0.75*dualWheelSep - 0.5*aj,
        dualWheelSep - aj, dualWheelSep,
        dualWheelSep + aj, dualWheelSep + aj + 0.10,
        np.sqrt((0.5*tandemAxleSep)**2 + (0.5*dualWheelSep)**2),
        np.sqrt((0.5*tandemAxleSep)**2 + (0.75*dualWheelSep - 0.5*aj)**2),
        np.sqrt((0.5*tandemAxleSep)**2 + (dualWheelSep - aj)**2),
        np.sqrt((0.5*tandemAxleSep)**2 + dualWheelSep**2),
        np.sqrt((0.5*tandemAxleSep)**2 + (dualWheelSep + aj)**2),
        np.sqrt((0.5*tandemAxleSep)**2 + (dualWheelSep + aj + 0.10)**2),
        np.sqrt(tandemAxleSep**2 + (0.5*dualWheelSep)**2),
        np.sqrt(tandemAxleSep**2 + (0.75*dualWheelSep - 0.5*aj)**2),
        np.sqrt(tandemAxleSep**2 + (dualWheelSep - aj)**2),
        np.sqrt(tandemAxleSep**2 + dualWheelSep**2),
        np.sqrt(tandemAxleSep**2 + (dualWheelSep + aj)**2),
        np.sqrt(tandemAxleSep**2 + (dualWheelSep + aj + 0.10)**2)
    ])
    auxR4 = np.array([
        0.5*dualWheelSep, 0.25*dualWheelSep + 0.5*aj,
        aj, 0.01, aj, aj+0.10,
        np.sqrt((0.5*tandemAxleSep)**2 + (0.5*dualWheelSep)**2),
        np.sqrt((0.5*tandemAxleSep)**2 + (0.25*dualWheelSep + 0.5*aj)**2),
        np.sqrt((0.5*tandemAxleSep)**2 + aj**2),
        1.5*tandemAxleSep,
        np.sqrt((0.5*tandemAxleSep)**2 + aj**2),
        np.sqrt((0.5*tandemAxleSep)**2 + (aj+0.10)**2),
        np.sqrt(tandemAxleSep**2 + (0.5*dualWheelSep)**2),
        np.sqrt(tandemAxleSep**2 + (0.25*dualWheelSep + 0.5*aj)**2),
        np.sqrt(tandemAxleSep**2 + aj**2),
        tandemAxleSep,
        np.sqrt(tandemAxleSep**2 + aj**2),
        np.sqrt(tandemAxleSep**2 + (aj+0.10)**2)
    ])
    auxR5 = np.array([
        auxR1[0], auxR1[1], auxR1[2], auxR1[3], auxR1[4], auxR1[5],
        auxR3[6], auxR3[7], auxR3[8], auxR3[9], auxR3[10], auxR3[11],
        0.5*dualWheelSep, 0.75*dualWheelSep - 0.5*aj,
        dualWheelSep - aj, dualWheelSep,
        dualWheelSep + aj, dualWheelSep + aj + 0.10
    ])
    auxR6 = np.array([
        auxR2[0], auxR2[1], auxR2[2], auxR2[3], auxR2[4], auxR2[5],
        auxR4[6], auxR4[7], auxR4[8], auxR4[9], auxR4[10], auxR4[11],
        0.5*dualWheelSep, 0.25*dualWheelSep + 0.5*aj,
        aj, 0.01, aj, aj+0.10
    ])

    # 角度定义（保持与原MATLAB一致）
    auxAlpha1 = np.array([
        np.arctan(2*tandemAxleSep/dualWheelSep),
        np.arctan(tandemAxleSep/(0.75*dualWheelSep - 0.5*aj)),
        np.arctan(tandemAxleSep/(dualWheelSep - aj)),
        np.arctan(tandemAxleSep/dualWheelSep),
        np.arctan(tandemAxleSep/(dualWheelSep + aj)),
        np.arctan(tandemAxleSep/(dualWheelSep + aj + 0.10)),
        np.arctan(3*tandemAxleSep/dualWheelSep),
        np.arctan(1.5*tandemAxleSep/(0.75*dualWheelSep - 0.5*aj)),
        np.arctan(1.5*tandemAxleSep/(dualWheelSep - aj)),
        np.arctan(1.5*tandemAxleSep/dualWheelSep),
        np.arctan(1.5*tandemAxleSep/(dualWheelSep + aj)),
        np.arctan(1.5*tandemAxleSep/(dualWheelSep + aj + 0.10)),
        np.arctan(4*tandemAxleSep/dualWheelSep),
        np.arctan(2*tandemAxleSep/(0.75*dualWheelSep - 0.5*aj)),
        np.arctan(2*tandemAxleSep/(dualWheelSep - aj)),
        np.arctan(2*tandemAxleSep/dualWheelSep),
        np.arctan(2*tandemAxleSep/(dualWheelSep + aj)),
        np.arctan(2*tandemAxleSep/(dualWheelSep + aj + 0.10))
    ])
    auxAlpha2 = np.array([
        np.pi - np.arctan(2*tandemAxleSep/dualWheelSep),
        np.pi - np.arctan(tandemAxleSep/(0.25*dualWheelSep + 0.5*aj)),
        np.pi - np.arctan(tandemAxleSep/aj),
        0.5*np.pi,
        np.arctan(tandemAxleSep/aj),
        np.arctan(tandemAxleSep/(aj+0.10)),
        np.pi - np.arctan(3*tandemAxleSep/dualWheelSep),
        np.pi - np.arctan(1.5*tandemAxleSep/(0.25*dualWheelSep + 0.5*aj)),
        np.pi - np.arctan(1.5*tandemAxleSep/aj),
        0.5*np.pi,
        np.arctan(1.5*tandemAxleSep/aj),
        np.arctan(1.5*tandemAxleSep/(aj+0.10)),
        np.pi - np.arctan(4*tandemAxleSep/dualWheelSep),
        np.pi - np.arctan(2*tandemAxleSep/(0.25*dualWheelSep + 0.5*aj)),
        np.pi - np.arctan(2*tandemAxleSep/aj),
        0.5*np.pi,
        np.arctan(2*tandemAxleSep/aj),
        np.arctan(2*tandemAxleSep/(aj+0.10))
    ])
    auxAlpha3 = np.array([
        0, 0, 0, 0, 0, 0,
        np.arctan(tandemAxleSep/dualWheelSep),
        np.arctan(0.5*tandemAxleSep/(0.75*dualWheelSep - 0.5*aj)),
        np.arctan(0.5*tandemAxleSep/(dualWheelSep - aj)),
        np.arctan(0.5*tandemAxleSep/dualWheelSep),
        np.arctan(0.5*tandemAxleSep/(dualWheelSep + aj)),
        np.arctan(0.5*tandemAxleSep/(dualWheelSep + aj + 0.10)),
        np.arctan(2*tandemAxleSep/dualWheelSep),
        np.arctan(tandemAxleSep/(0.75*dualWheelSep - 0.5*aj)),
        np.arctan(tandemAxleSep/(dualWheelSep - aj)),
        np.arctan(tandemAxleSep/dualWheelSep),
        np.arctan(tandemAxleSep/(dualWheelSep + aj)),
        np.arctan(tandemAxleSep/(dualWheelSep + aj + 0.10))
    ])
    auxAlpha4 = np.array([
        np.pi, np.pi, np.pi, 0, 0, 0,
        np.pi - np.arctan(tandemAxleSep/dualWheelSep),
        np.pi - np.arctan(0.5*tandemAxleSep/(0.25*dualWheelSep + 0.5*aj)),
        np.pi - np.arctan(0.5*tandemAxleSep/aj),
        0.5*np.pi,
        np.arctan(0.5*tandemAxleSep/aj),
        np.arctan(0.5*tandemAxleSep/(aTridem[j]*0.01 + 0.10)),
        np.pi - np.arctan(2*tandemAxleSep/dualWheelSep),
        np.pi - np.arctan(tandemAxleSep/(0.25*dualWheelSep + 0.5*aj)),
        np.pi - np.arctan(tandemAxleSep/aj),
        0.5*np.pi,
        np.arctan(tandemAxleSep/aj),
        np.arctan(tandemAxleSep/(aTridem[j]*0.01 + 0.10))
    ])
    auxAlpha5 = np.array([
        np.arctan(-2*tandemAxleSep/dualWheelSep),
        np.arctan(-tandemAxleSep/(0.75*dualWheelSep - 0.5*aj)),
        np.arctan(-tandemAxleSep/(dualWheelSep - aj)),
        np.arctan(-tandemAxleSep/dualWheelSep),
        np.arctan(-tandemAxleSep/(dualWheelSep + aj)),
        np.arctan(-tandemAxleSep/(dualWheelSep + aj + 0.10)),
        np.arctan(-tandemAxleSep/dualWheelSep),
        np.arctan(-0.5*tandemAxleSep/(0.75*dualWheelSep - 0.5*aj)),
        np.arctan(-0.5*tandemAxleSep/(dualWheelSep - aj)),
        np.arctan(-0.5*tandemAxleSep/dualWheelSep),
        np.arctan(-0.5*tandemAxleSep/(dualWheelSep + aj)),
        np.arctan(-0.5*tandemAxleSep/(dualWheelSep + aj + 0.10)),
        0, 0, 0, 0, 0, 0
    ])
    auxAlpha6 = np.array([
        np.pi + np.arctan(2*tandemAxleSep/dualWheelSep),
        np.pi + np.arctan(tandemAxleSep/(0.25*dualWheelSep + 0.5*aj)),
        np.pi + np.arctan(tandemAxleSep/aj),
        -0.5*np.pi,
        np.arctan(-tandemAxleSep/aj),
        np.arctan(-tandemAxleSep/(aj+0.10)),
        np.pi + np.arctan(tandemAxleSep/dualWheelSep),
        np.pi + np.arctan(0.5*tandemAxleSep/(0.25*dualWheelSep + 0.5*aj)),
        np.pi + np.arctan(0.5*tandemAxleSep/aj),
        -0.5*np.pi,
        np.arctan(-0.5*tandemAxleSep/aj),
        np.arctan(-0.5*tandemAxleSep/(aTridem[j]*0.01 + 0.10)),
        np.pi, np.pi, np.pi, 0, 0, 0
    ])

    auxAlpha1 = np.ones((len(z), 1)) * auxAlpha1
    auxAlpha2 = np.ones((len(z), 1)) * auxAlpha2
    auxAlpha3 = np.ones((len(z), 1)) * auxAlpha3
    auxAlpha4 = np.ones((len(z), 1)) * auxAlpha4
    auxAlpha5 = np.ones((len(z), 1)) * auxAlpha5
    auxAlpha6 = np.ones((len(z), 1)) * auxAlpha6

    if axlesTridem[k-1, j] != 0:
        sigmaZ1, sigmaR1, sigmaT1 = MLE_sigma(qj, aj, auxR1, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
        sigmaZ2, sigmaR2, sigmaT2 = MLE_sigma(qj, aj, auxR2, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
        sigmaZ3, sigmaR3, sigmaT3 = MLE_sigma(qj, aj, auxR3, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
        sigmaZ4, sigmaR4, sigmaT4 = MLE_sigma(qj, aj, auxR4, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
        sigmaZ5, sigmaR5, sigmaT5 = MLE_sigma(qj, aj, auxR5, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
        sigmaZ6, sigmaR6, sigmaT6 = MLE_sigma(qj, aj, auxR6, z,
                                              0.01 * paveDepths[:-1],
                                              layersE[:, j], layersv[:, j])
    else:
        sigmaZ1 = sigmaR1 = sigmaT1 = np.zeros((len(z), nrTr))
        sigmaZ2 = sigmaR2 = sigmaT2 = np.zeros((len(z), nrTr))
        sigmaZ3 = sigmaR3 = sigmaT3 = np.zeros((len(z), nrTr))
        sigmaZ4 = sigmaR4 = sigmaT4 = np.zeros((len(z), nrTr))
        sigmaZ5 = sigmaR5 = sigmaT5 = np.zeros((len(z), nrTr))
        sigmaZ6 = sigmaR6 = sigmaT6 = np.zeros((len(z), nrTr))

    sigmaZtridem[:, :, j, k-1] = sigmaZ1 + sigmaZ2 + sigmaZ3 + sigmaZ4 + sigmaZ5 + sigmaZ6

    sigmaX1 = sigmaR1 * np.cos(auxAlpha1)**2 + sigmaT1 * np.sin(auxAlpha1)**2
    sigmaX2 = sigmaR2 * np.cos(auxAlpha2)**2 + sigmaT2 * np.sin(auxAlpha2)**2
    sigmaX3 = sigmaR3 * np.cos(auxAlpha3)**2 + sigmaT3 * np.sin(auxAlpha3)**2
    sigmaX4 = sigmaR4 * np.cos(auxAlpha4)**2 + sigmaT4 * np.sin(auxAlpha4)**2
    sigmaX5 = sigmaR5 * np.cos(auxAlpha5)**2 + sigmaT5 * np.sin(auxAlpha5)**2
    sigmaX6 = sigmaR6 * np.cos(auxAlpha6)**2 + sigmaT6 * np.sin(auxAlpha6)**2
    sigmaY1 = sigmaR1 * np.sin(auxAlpha1)**2 + sigmaT1 * np.cos(auxAlpha1)**2
    sigmaY2 = sigmaR2 * np.sin(auxAlpha2)**2 + sigmaT2 * np.cos(auxAlpha2)**2
    sigmaY3 = sigmaR3 * np.sin(auxAlpha3)**2 + sigmaT3 * np.cos(auxAlpha3)**2
    sigmaY4 = sigmaR4 * np.sin(auxAlpha4)**2 + sigmaT4 * np.cos(auxAlpha4)**2
    sigmaY5 = sigmaR5 * np.sin(auxAlpha5)**2 + sigmaT5 * np.cos(auxAlpha5)**2
    sigmaY6 = sigmaR6 * np.sin(auxAlpha6)**2 + sigmaT6 * np.cos(auxAlpha6)**2
    tauXY1 = (sigmaR1 - sigmaT1) * np.sin(auxAlpha1) * np.cos(auxAlpha1)
    tauXY2 = (sigmaR2 - sigmaT2) * np.sin(auxAlpha2) * np.cos(auxAlpha2)
    tauXY3 = (sigmaR3 - sigmaT3) * np.sin(auxAlpha3) * np.cos(auxAlpha3)
    tauXY4 = (sigmaR4 - sigmaT4) * np.sin(auxAlpha4) * np.cos(auxAlpha4)
    tauXY5 = (sigmaR5 - sigmaT5) * np.sin(auxAlpha5) * np.cos(auxAlpha5)
    tauXY6 = (sigmaR6 - sigmaT6) * np.sin(auxAlpha6) * np.cos(auxAlpha6)

    sigmaXtridem[:, :, j, k-1] = sigmaX1 + sigmaX2 + sigmaX3 + sigmaX4 + sigmaX5 + sigmaX6
    sigmaYtridem[:, :, j, k-1] = sigmaY1 + sigmaY2 + sigmaY3 + sigmaY4 + sigmaY5 + sigmaY6
    tauXYtridem[:, :, j, k-1] = tauXY1 + tauXY2 + tauXY3 + tauXY4 + tauXY5 + tauXY6

    auxE_z = getAuxEfromE(0.01 * np.cumsum(paveDepths), z, layersE[:, j])
    auxv_z = getAuxEfromE(0.01 * np.cumsum(paveDepths), z, layersv[:, j])
    auxE_z = auxE_z[:, np.newaxis] * np.ones((1, nrTr))
    auxv_z = auxv_z[:, np.newaxis] * np.ones((1, nrTr))

    epsXtridem[:, :, j, k-1] = (1/auxE_z) * (sigmaXtridem[:, :, j, k-1] -
                                    auxv_z * (sigmaYtridem[:, :, j, k-1] + sigmaZtridem[:, :, j, k-1]))
    epsYtridem[:, :, j, k-1] = (1/auxE_z) * (sigmaYtridem[:, :, j, k-1] -
                                    auxv_z * (sigmaXtridem[:, :, j, k-1] + sigmaZtridem[:, :, j, k-1]))
    epsZtridem[:, :, j, k-1] = (1/auxE_z) * (sigmaZtridem[:, :, j, k-1] -
                                    auxv_z * (sigmaXtridem[:, :, j, k-1] + sigmaYtridem[:, :, j, k-1]))
    gmXYtridem[:, :, j, k-1] = (2/auxE_z) * (1+auxv_z) * tauXYtridem[:, :, j, k-1]
    epsHtridem[:, :, j, k-1] = 0.5 * (epsXtridem[:, :, j, k-1] + epsYtridem[:, :, j, k-1]) - \
                                 np.sqrt(0.25 * (epsXtridem[:, :, j, k-1] - epsYtridem[:, :, j, k-1])**2 +
                                         gmXYtridem[:, :, j, k-1]**2)