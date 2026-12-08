import numpy as np

def getAuxEfromE(zShort, zLong, E):
    """
    将定义在较浅深度向量 zShort 上的值 E 扩展到较深深度向量 zLong 上，
    采用分段常数插值（右连续）。

    Parameters
    ----------
    zShort : array_like
        较短的深度向量（递增），通常为层底累计深度。
    zLong : array_like
        较长的深度向量，即所有计算点的深度。
    E : array_like
        与 zShort 对应位置上的值。

    Returns
    -------
    auxE : ndarray
        与 zLong 形状相同的一维数组，包含扩展后的值。
    """
    # 转换为 NumPy 数组以确保向量化操作
    zShort = np.asarray(zShort)
    zLong = np.asarray(zLong)
    E = np.asarray(E)

    # 初始化输出数组
    auxE = np.zeros_like(zLong, dtype=float)

    # 情况1：深度 <= 第一个分段点
    mask = zLong <= zShort[0]
    auxE[mask] = E[0]

    # 情况2：分段区间 (zShort[i-1], zShort[i]]
    for i in range(1, len(zShort)):
        mask = (zLong <= zShort[i]) & (zLong > zShort[i-1])
        auxE[mask] = E[i]

    return auxE
