import numpy as np
from scipy.special import jv  # 贝塞尔函数 jv(nu, x)

def MLE_sigma(q, a, x, z, H, E, nu):
    """
    多层弹性体系应力计算 (sigmaZ, sigmaR, sigmaT)
    
    参数
    ----------
    q : float
        荷载压强 (Pa)
    a : float
        接触半径 (m)
    x : array_like
        径向距离向量 (m)
    z : array_like
        深度向量 (m)
    H : array_like
        各层厚度 (m)，长度 = nLayers - 1 (路基不计入厚度，但作为最后一层)
    E : array_like
        各层弹性模量 (Pa)，长度 = nLayers
    nu : array_like
        各层泊松比，长度 = nLayers
    
    返回
    ----------
    sigmaZ, sigmaR, sigmaT : ndarray
        形状均为 (len(z), len(x)) 的应力矩阵 (Pa)
    """
    # 转换为列向量并确保一维
    x = np.asarray(x).flatten()
    z = np.asarray(z).flatten()
    H = np.asarray(H).flatten()
    E = np.asarray(E).flatten()
    nu = np.asarray(nu).flatten()
    
    nLayers = len(E)
    sumH = np.sum(H)                     # 表面到路基顶面的总厚度
    
    # 归一化深度向量 Lambda (包括表面、各层底、以及一个非常大值)
    cumH = np.cumsum(H)
    Lambda = np.concatenate(([0.0], cumH / sumH, [1e3]))
    
    # 归一化深度 L = z / sumH
    L = z / sumH
    # 归一化径向距离 ro = x / sumH
    ro = x / sumH
    # 归一化接触半径 alpha = a / sumH
    alpha = a / sumH
    
    # 确定每个计算点 z 所处的层索引 (原 MATLAB 的 ind)
    # ind = 第一个 Lambda > L 的位置 (1-based)
    # Python 中 searchsorted 返回第一个使得 Lambda >= L 的索引 (0-based)
    # 因为 Lambda[0]=0, 且 L>=0，所以 ind 至少为 1。
    # 原 MATLAB 中 ind 用于访问 A(:, ind-1)，因此 Python 中 layer_idx = ind - 1
    ind = np.searchsorted(Lambda, L, side='right')  # 返回插入位置，使得 Lambda[loc-1] <= L < Lambda[loc]
    # 确保 ind 不超过 Lambda 长度，但 Lambda 最后一个为 1e3，肯定大于所有 L
    # 转换为层索引（0-based）
    layer_idx = ind - 1   # 注意：原代码中 Lambda 和层的关系：
    # 第1层：0 <= depth < H1/sumH   => 对应 Lambda[0] 到 Lambda[1]
    # 第2层：H1/sumH <= depth < (H1+H2)/sumH => 对应 Lambda[1] 到 Lambda[2]
    # 因此若 L 位于第 k 层，则 ind = k (1-based)，layer_idx = k-1 (0-based)
    # 但注意当 L 恰好等于某一层底时，Lambda[ind] = 该层底，而 ind = 位置+1，导致 layer_idx = 该层索引，
    # 这符合原 MATLAB 的逻辑（因为 ind-1 索引到该层）。
    
    # 定义 m 向量 (积分变量)
    m = np.arange(0, 50.5, 0.5)   # 0:0.5:50
    m[0] = 1e-5                    # 第一个点避开 0
    m = m.reshape(-1, 1)           # 列向量
    
    n_m = len(m)
    
    # 预先计算每个 m 对应的 A, B, C, D (每层)
    A = np.zeros((n_m, nLayers))
    B = np.zeros((n_m, nLayers))
    C = np.zeros((n_m, nLayers))
    D = np.zeros((n_m, nLayers))
    
    for i in range(n_m):
        a_i, b_i, c_i, d_i, _, _, _, _, _, _, _ = MLE_bc(m[i, 0], H, E, nu)
        A[i, :] = a_i
        B[i, :] = b_i
        C[i, :] = c_i
        D[i, :] = d_i
    
    # 输出初始化
    nz = len(z)
    nx = len(x)
    sigmaZ = np.zeros((nz, nx))
    sigmaR = np.zeros((nz, nx))
    sigmaT = np.zeros((nz, nx))
    
    # 预计算一些公共项
    # 对于每个 x 点，计算 ro_j (标量)
    # 对于每个 z 点，需要 L_i，Lambda_low = Lambda[layer_idx], Lambda_up = Lambda[layer_idx+1]
    # 注意：在积分中，表达式使用了 Lambda(ind(i)) 和 Lambda(ind(i)-1)
    # 因为 ind(i) = layer_idx+1，所以 Lambda[ind(i)] = Lambda[layer_idx+1]
    #            Lambda[ind(i)-1] = Lambda[layer_idx]
    # 因此对于第 layer_idx 层（0-based），上界为 Lambda[layer_idx+1]，下界为 Lambda[layer_idx]
    
    # 为了循环中避免重复计算，提前获取每个 z 的层索引和对应的 Lambda 上下界
    layer_idx_z = layer_idx                      # 长度 nz
    Lambda_low = Lambda[layer_idx_z]             # 层底深度（归一化，但注意：第1层的下界是0）
    Lambda_up = Lambda[layer_idx_z + 1]          # 上层底深度（即当前层底）
    
    # 由于 MLE_bc 返回的 A,B,C,D 对应每一层（索引 0 .. nLayers-1）
    # 注意：原代码中 A(:, ind(i)-1) 等，ind(i)-1 即为 layer_idx_z，与层索引一致。
    
    # 对于每个 x 点（径向位置）
    for j in range(nx):
        ro_j = ro[j]
        # 预计算 besselj0 和 besselj1 对于所有 m 的公共部分（依赖于 ro_j）
        # 注意 besselj 参数顺序：jv(nu, x) 中 nu 为阶数，x 为自变量
        # 我们需要 j0(m*ro_j) 和 j1(m*ro_j)
        m_ro = m * ro_j
        J0_m_ro = jv(0, m_ro).flatten()   # 长度为 n_m
        J1_m_ro = jv(1, m_ro).flatten()
        
        # 对于每个 z 点
        for i in range(nz):
            L_i = L[i]
            lay = layer_idx_z[i]                # 当前层索引 (0-based)
            # 该层对应的上下界
            Lambda_low_i = Lambda_low[i]
            Lambda_up_i = Lambda_up[i]
            
            # 提取该层的 A,B,C,D (所有 m)
            A_m = A[:, lay]
            B_m = B[:, lay]
            C_m = C[:, lay]
            D_m = D[:, lay]
            nu_i = nu[lay]                      # 该层泊松比
            
            # 计算指数因子
            # exp(-m*(Lambda_up - L_i))
            exp_up = np.exp(-m.flatten() * (Lambda_up_i - L_i))
            # exp(-m*(L_i - Lambda_low_i))
            exp_low = np.exp(-m.flatten() * (L_i - Lambda_low_i))
            
            # ====== 垂直应力 sigmaZ ======
            # 公式 B4a (乘以 -1 符号调整)
            # term1 = A - C*(1-2nu - m*L) * exp_up
            # term2 = B + D*(1-2nu + m*L) * exp_low
            term1 = A_m - C_m * (1 - 2*nu_i - m.flatten() * L_i) * exp_up
            term2 = B_m + D_m * (1 - 2*nu_i + m.flatten() * L_i) * exp_low
            Rs_z = -m.flatten() * J0_m_ro * (term1 + term2)
            Rs_z = -Rs_z   # 符号修正 (原代码乘以 -1)
            
            # ====== 径向应力 sigmaR ======
            # 公式 B4b
            # 第一部分：(m*J0 - (1/ro)*J1) * [ (A + C*(1+m*L))*exp_up + (B - D*(1-m*L))*exp_low ]
            part1_factor = m.flatten() * J0_m_ro - (1.0/ro_j) * J1_m_ro if ro_j != 0 else m.flatten() * J0_m_ro
            term1_R = A_m + C_m * (1 + m.flatten() * L_i)
            term2_R = B_m - D_m * (1 - m.flatten() * L_i)
            part1 = part1_factor * (term1_R * exp_up + term2_R * exp_low)
            # 第二部分：2*nu*m*J0 * [ C*exp_up - D*exp_low ]
            part2 = 2 * nu_i * m.flatten() * J0_m_ro * (C_m * exp_up - D_m * exp_low)
            Rs_r = part1 + part2
            Rs_r = -Rs_r   # 符号修正
            
            # ====== 切向应力 sigmaT ======
            # 公式 B4c
            # 第一部分：(1/ro)*J1 * [ (A + C*(1+m*L))*exp_up + (B - D*(1-m*L))*exp_low ]
            part1_T = (1.0/ro_j) * J1_m_ro if ro_j != 0 else 0.0
            part1_T = part1_T * (term1_R * exp_up + term2_R * exp_low)
            # 第二部分：2*nu*m*J0 * [ C*exp_up - D*exp_low ] （与 sigmaR 相同）
            part2_T = 2 * nu_i * m.flatten() * J0_m_ro * (C_m * exp_up - D_m * exp_low)
            Rs_t = part1_T + part2_T
            Rs_t = -Rs_t   # 符号修正
            
            # 积分：采用梯形法则
            # 积分变量为 m，被积函数 f(m) = Rs * (alpha) * J1(m*alpha) / m? 
            # 原公式：sigma = q * alpha * sum( (Rs_i+Rs_{i+1})/2 / ((m_i+m_{i+1})/2) * J1( (m_i+m_{i+1})/2 * alpha ) * dm )
            # 注意原代码中分母使用了 (m_i+m_{i+1})/2，分子为 (Rs_i+Rs_{i+1})/2，再乘以 diff(m)，最后乘以 q*alpha
            # 这里我们逐点计算，然后积分
            
            # 为了避免除零，m 从 1e-5 开始，没问题
            if n_m > 1:
                # 计算 m 相邻点的平均值
                m_mid = (m[:-1] + m[1:]) / 2.0
                # Rs 的平均值
                Rs_z_mid = (Rs_z[:-1] + Rs_z[1:]) / 2.0
                Rs_r_mid = (Rs_r[:-1] + Rs_r[1:]) / 2.0
                Rs_t_mid = (Rs_t[:-1] + Rs_t[1:]) / 2.0
                # J1(m_mid * alpha)
                J1_mid = jv(1, m_mid.flatten() * alpha)
                # 积分步长 dm = diff(m)
                dm = np.diff(m.flatten())
                # 计算积分项
                integrand_z = Rs_z_mid / m_mid.flatten() * J1_mid * dm
                integrand_r = Rs_r_mid / m_mid.flatten() * J1_mid * dm
                integrand_t = Rs_t_mid / m_mid.flatten() * J1_mid * dm
                sigmaZ[i, j] = q * alpha * np.sum(integrand_z)
                sigmaR[i, j] = q * alpha * np.sum(integrand_r)
                sigmaT[i, j] = q * alpha * np.sum(integrand_t)
            else:
                # 只有一个 m 的情况（实际不会发生）
                sigmaZ[i, j] = q * alpha * Rs_z[0] / m[0,0] * jv(1, m[0,0]*alpha)
                sigmaR[i, j] = q * alpha * Rs_r[0] / m[0,0] * jv(1, m[0,0]*alpha)
                sigmaT[i, j] = q * alpha * Rs_t[0] / m[0,0] * jv(1, m[0,0]*alpha)
    
    return sigmaZ, sigmaR, sigmaT