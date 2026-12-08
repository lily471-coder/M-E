import numpy as np

def getZfromPaveDepth(paveDepth):
    """
    根据路面各层厚度生成计算点的深度向量（米），遵循 MEPDG 手册建议。

    Parameters
    ----------
    paveDepth : array_like
        各层厚度（厘米），包括路基厚度（会被自动忽略最后一个元素）。

    Returns
    -------
    z : ndarray
        深度向量（米），按升序排列，包含以下位置：
        - 0.005 m (表面下 5 mm)
        - 第一层中点 (0.5 * 第一层底深度)
        - 各层底略高于界面 (层底深度 - 0.002 m)
        - 各层之间的中点
        - 最后一层底深度 + 0.01 m
        - 最后一层底深度 + 0.15 m
    """
    # 转为 numpy 数组并展平为一维
    paveDepth = np.asarray(paveDepth).flatten()
    # 移除最后一个元素（路基厚度，不需要）
    paveDepth = paveDepth[:-1]
    # 累计厚度，从厘米转换为米（1 cm = 0.01 m）
    z = 0.01 * np.cumsum(paveDepth)
    # 将层底计算点向上偏移 0.002 m，使 MLE 计算位于上层
    z = z - 0.002

    # 保存原始第一层底深度（用于后续添加第一层中点）
    first_depth_original = z[0] if len(z) > 0 else 0.0

    # 计算相邻两个深度之间的中点
    midpoints = np.convolve(z, [0.5, 0.5], mode='valid')
    # 拼接原始深度和中点
    z = np.concatenate([z, midpoints])
    # 添加第一层中点（0.5 * 第一层底深度）
    z = np.concatenate([[0.5 * first_depth_original], z])
    # 升序排序
    z = np.sort(z)

    # 添加表面点（0.005 m）以及路基内部两个点
    z = np.concatenate([[0.005], z, [z[-1] + 0.01, z[-1] + 0.15]])

    return z
