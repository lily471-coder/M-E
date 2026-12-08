import numpy as np
from scipy.special import jv

def MLE_w(p, a, x, z, m, H, E, nu):
    """
    计算多层弹性体系的竖向位移（挠度）

    参数
    ----------
    p : float
        荷载压强 (Pa)
    a : float
        接触半径 (m)
    x : float
        径向距离 (m)（标量）
    z : float
        深度 (m)（标量）
    m : array_like
        波数向量 (1/m)
    H : array_like
        各层厚度 (m)，长度 = nLayers - 1（路基不计厚度）
    E : array_like
        各层弹性模量 (Pa)，长度 = nLayers
    nu : array_like
        各层泊松比，长度 = nLayers

    返回
    ----------
    w : float
        竖向位移 (m)
    Rs : ndarray
        被积函数值（与 m 同长度）
    Lind : float
        Lambda(ind)（当前层底归一化深度）
    Lind1 : float
        Lambda(ind-1)（当前层顶归一化深度）
    ind : int
        当前深度所在层索引（1‑based）
    sumH : float
        表面到路基顶面的总厚度 (m)
    Lambda : ndarray
        归一化深度向量
    A, B, C, D : ndarray
        各 m 值对应的各层积分常数（形状 len(m) x nLayers）
    L : float
        归一化深度 z/sumH
    """
    # 确保输入为 numpy 数组并拉直
    m = np.asarray(m).flatten() + 1e-16   # 避免 m=0
    H = np.asarray(H).flatten()
    E = np.asarray(E).flatten()
    nu = np.asarray(nu).flatten()

    nLayers = len(E)
    sumH = np.sum(H)                      # 路面结构总厚度（不含路基）
    # 归一化深度向量（含表面、各层底、以及一个大值）
    cumH = np.cumsum(H)
    Lambda = np.concatenate(([0.0], cumH / sumH, [1e3]))

    L = z / sumH                          # 归一化深度
    ro = x / sumH                         # 归一化径向距离
    alpha = a / sumH                      # 归一化接触半径

    # 确定计算点 z 所在的层（第一个 Lambda > L 的位置）
    # 注意：Lambda 严格递增，且 L 在 [0, 1] 之间，因此 ind 必然存在
    ind = np.searchsorted(Lambda, L, side='right')   # 0‑based 插入位置
    # 原 MATLAB 中 ind 是 1‑based 索引，且用于访问 A(:, ind-1)
    # 因此 Python 中层索引为 ind-1
    # 但这里直接保存 1‑based 索引以便输出与 MATLAB 一致
    ind_1based = ind                      # 已经是 1‑based（因为 Lambda[0]=0，L≥0，right 返回第一个 >L 的位置）
    # 注意：当 L 恰等于某一层底时，searchsorted(..., side='right') 返回该层底的下一个位置
    # 与原 MATLAB 的 find(Lambda>L,1) 行为一致

    # 对于所有 m 值，计算各层的积分常数 A,B,C,D
    n_m = len(m)
    A = np.zeros((n_m, nLayers))
    B = np.zeros((n_m, nLayers))
    C = np.zeros((n_m, nLayers))
    D = np.zeros((n_m, nLayers))

    for i in range(n_m):
        # 调用 MLE_bc（根据之前转换的版本）
        # 注意：MLE_bc 返回的 A,B,C,D 已经是各层（1..nLayers）的常数
        a_i, b_i, c_i, d_i, _, _, _, _, _, _, _ = MLE_bc(m[i], H, E, nu)
        A[i, :] = a_i
        B[i, :] = b_i
        C[i, :] = c_i
        D[i, :] = d_i

    # 提取当前层（ind_1based-1）的参数
    layer_idx = ind_1based - 1            # 0‑based 层索引
    A_m = A[:, layer_idx]
    B_m = B[:, layer_idx]
    C_m = C[:, layer_idx]
    D_m = D[:, layer_idx]
    nu_i = nu[layer_idx]
    Lambda_low = Lambda[ind_1based - 1]   # 层顶归一化深度
    Lambda_up = Lambda[ind_1based]        # 层底归一化深度

    # 计算指数项
    exp_up = np.exp(-m * (Lambda_up - L))     # exp(-m*(Lambda(ind)-L))
    exp_low = np.exp(-m * (L - Lambda_low))   # exp(-m*(L-Lambda(ind-1)))

    # 计算被积函数 Rs（公式见 Huang 2004 或 Caicedo 2018）
    # 注意原代码中系数带负号，且两项之间是减号（- ... - ...）
    # Rs = -(1+nu)/E * J0(m*ro) * [ (A - C*(2-4nu - m*L)) * exp_up
    #                                 - (B + D*(2-4nu + m*L)) * exp_low ]
    term1 = A_m - C_m * (2 - 4*nu_i - m * L)
    term2 = B_m + D_m * (2 - 4*nu_i + m * L)
    J0 = jv(0, m * ro)
    Rs = -(1 + nu_i) / E[layer_idx] * J0 * (term1 * exp_up - term2 * exp_low)

    # 积分计算 w
    if n_m > 1:
        # m 相邻点的平均值
        m_mid = (m[:-1] + m[1:]) / 2.0
        # Rs 的平均值
        Rs_mid = (Rs[:-1] + Rs[1:]) / 2.0
        # J1(m_mid * alpha)
        J1_mid = jv(1, m_mid * alpha)
        # 积分步长
        dm = np.diff(m)
        integrand = Rs_mid / m_mid * J1_mid * dm
        w = p * alpha * np.sum(integrand) * sumH
    else:
        # 只有一个 m 的情况（通常不会发生）
        w = Rs[0] * sumH

    # 返回辅助量
    Lind = Lambda_up
    Lind1 = Lambda_low
    return w, Rs, Lind, Lind1, ind_1based, sumH, Lambda, A, B, C, D, L