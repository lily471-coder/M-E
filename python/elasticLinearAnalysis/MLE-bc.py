import numpy as np

def MLE_bc(m, H, E, nu):
    """
    多层弹性体系边界条件计算 (MLE_bc)

    Parameters
    ----------
    m : float
        波数（或类似参数）
    H : array_like
        各层厚度（长度 nLayers）
    E : array_like
        各层弹性模量
    nu : array_like
        各层泊松比

    Returns
    -------
    A, B, C, D : ndarray
        各层积分常数向量（长度 nLayers）
    RM, LM, CM : ndarray
        传递矩阵（4×4×nLayers-1）
    nLayers : int
        层数
    F : ndarray
        指数因子数组
    dLambda : ndarray
        归一化厚度差
    Lambda : ndarray
        归一化深度（含扩展层）
    """
    # 转为列向量
    H = np.asarray(H).flatten()[:, np.newaxis]
    E = np.asarray(E).flatten()[:, np.newaxis]
    nu = np.asarray(nu).flatten()[:, np.newaxis]

    nLayers = len(E)
    sumH = np.sum(H)                     # 原始总厚度（用于归一化）
    # 扩展一个很大的厚度，便于计算（原代码取最大厚度×1000）
    H_ext = np.vstack([H, [[np.max(H) * 1e3]]])
    Lambda = np.cumsum(H_ext) / sumH      # 归一化深度，长度 nLayers+1
    Lambda = Lambda.flatten()

    # 第一层边界条件的 2×2 矩阵
    L1 = Lambda[0]
    exp_mL1 = np.exp(-m * L1)
    LM1 = np.array([[exp_mL1, 1],
                    [exp_mL1, -1]])
    RM1 = np.array([[-(1 - 2*nu[0,0]) * exp_mL1, 1 - 2*nu[0,0]],
                    [2*nu[0,0] * exp_mL1, 2*nu[0,0]]])

    # 归一化厚度差、指数因子、模量比
    dLambda = np.diff(np.concatenate(([0], Lambda)))   # 长度 nLayers+1
    F = np.exp(-m * dLambda)                           # 长度 nLayers+1
    R = (E[:-1,0] / E[1:,0]) * ((1 + nu[1:,0]) / (1 + nu[:-1,0]))  # 长度 nLayers-1

    n_interfaces = nLayers - 1
    LM = np.zeros((4, 4, n_interfaces))
    RM = np.zeros((4, 4, n_interfaces))
    InvLM = np.zeros((4, 4, n_interfaces))
    CM = np.zeros((4, 4, n_interfaces))

    # 逐界面计算传递矩阵
    for i in range(n_interfaces):   # i = 0 … nLayers-2 对应原 MATLAB 的 i = 1 … nLayers-1
        L_i = Lambda[i]             # 当前界面深度（归一化）
        nu_i = nu[i,0]              # 上层泊松比
        nu_ip1 = nu[i+1,0]          # 下层泊松比
        F_i = F[i]                  # 当前层指数因子
        F_ip1 = F[i+1]              # 下一层指数因子
        R_i = R[i]                  # 模量比

        # 构建 LM 矩阵 (4×4)
        LM[:,:,i] = np.array([
            [1,  F_i, -(1 - 2*nu_i - m*L_i),   (1 - 2*nu_i + m*L_i)*F_i],
            [1, -F_i,  2*nu_i + m*L_i,         (2*nu_i - m*L_i)*F_i],
            [1,  F_i,  1 + m*L_i,             -(1 - m*L_i)*F_i],
            [1, -F_i, -(2 - 4*nu_i - m*L_i),  -(2 - 4*nu_i + m*L_i)*F_i]
        ])
        InvLM[:,:,i] = np.linalg.inv(LM[:,:,i])

        # 构建 RM 矩阵 (4×4)
        RM[:,:,i] = np.array([
            [F_ip1,          1,     -(1 - 2*nu_ip1 - m*L_i)*F_ip1,       1 - 2*nu_ip1 + m*L_i],
            [F_ip1,         -1,     (2*nu_ip1 + m*L_i)*F_ip1,            2*nu_ip1 - m*L_i],
            [R_i*F_ip1,     R_i,    (1 + m*L_i)*R_i*F_ip1,              -(1 - m*L_i)*R_i],
            [R_i*F_ip1,    -R_i,   -(2 - 4*nu_ip1 - m*L_i)*R_i*F_ip1,  -(2 - 4*nu_ip1 + m*L_i)*R_i]
        ])

        CM[:,:,i] = InvLM[:,:,i] @ RM[:,:,i]

    # 累乘得到 FM (4×4)
    FM = CM[:,:,0]
    for i in range(1, n_interfaces):
        FM = FM @ CM[:,:,i]

    # 取 FM 的第2、4列 (MATLAB 索引 2 和 4 → Python 索引 1 和 3)
    FM_sub = FM[:, [1, 3]]          # 形状 (4,2)

    # 求解 Bn, Dn
    LM1_RM1 = np.hstack([LM1, RM1])  # 2×4
    M = LM1_RM1 @ FM_sub             # 2×2
    rhs = np.array([[1], [0]])       # 2×1
    BnDn = np.linalg.solve(M, rhs).flatten()   # [Bn; Dn]

    # 初始化各层常数向量
    A = np.zeros(nLayers)
    B = np.zeros(nLayers)
    C = np.zeros(nLayers)
    D = np.zeros(nLayers)
    B[-1] = BnDn[0]
    D[-1] = BnDn[1]

    # 从下往上回代
    for i in range(nLayers-2, -1, -1):
        BC = CM[:,:,i] @ np.array([A[i+1], B[i+1], C[i+1], D[i+1]])
        A[i] = BC[0]
        B[i] = BC[1]
        C[i] = BC[2]
        D[i] = BC[3]

    return A, B, C, D, RM, LM, CM, nLayers, F, dLambda, Lambda