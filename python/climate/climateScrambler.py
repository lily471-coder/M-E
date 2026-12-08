import numpy as np
import pandas as pd
import os
import pickle
from datetime import datetime

def climateScrambler(climateRecord, climateRandomSeed, designLife, dateOpenToTraffic, verbose=0):
    """
    前端函数：根据插值的 INIA 记录或 Level-1 气候记录生成项目场址的模拟气候变量。

    参数
    ----------
    climateRecord : numpy.ndarray
        形状为 (N, 6) 的数组，列依次为：
        - 时间戳（datetime64 或 pandas.Timestamp）
        - 温度
        - 相对湿度
        - 风速
        - 降雨量
        - 太阳辐射
    climateRandomSeed : int
        用于选择随机年份向量的行索引（1 到 50）
    designLife : int
        设计寿命（年）
    dateOpenToTraffic : datetime 或 pandas.Timestamp
        通车日期，用于截断早于此日期的数据
    verbose : int, optional
        是否打印详细信息，默认为 0

    返回
    -------
    climateMatrix : numpy.ndarray
        形状为 (M, 6) 的数组，列顺序与输入相同，包含模拟后的气候数据
    """
    if verbose:
        print('climateScrambler:: 开始处理')

    # 1. 解包输入矩阵
    timestamp = climateRecord[:, 0]
    temp = climateRecord[:, 1]
    hum = climateRecord[:, 2]
    wspd = climateRecord[:, 3]
    rain = climateRecord[:, 4]
    srad = climateRecord[:, 5]

    # 确保时间戳为 pandas Timestamp 类型，方便提取年份
    if not isinstance(timestamp[0], (pd.Timestamp, datetime)):
        try:
            timestamp = pd.to_datetime(timestamp)
        except Exception as e:
            raise TypeError("时间戳列必须为 datetime64、pandas.Timestamp 或可转换的格式") from e

    # 提取年份范围
    years = np.array([ts.year for ts in timestamp])
    firstYear = years.min()
    lastYear = years.max()

    if verbose:
        print(f'climateScrambler:: 原始气候年份范围 {firstYear} - {lastYear}')

    # 2. 加载或生成随机种子矩阵
    seed_file = './dataFiles/climateRandomSeed.pkl'
    os.makedirs('./dataFiles', exist_ok=True)

    # 检查缓存文件是否存在且有效
    use_cached = False
    if os.path.exists(seed_file):
        with open(seed_file, 'rb') as f:
            cache = pickle.load(f)
        cached_matrix = cache['randomSeedMatrix']
        cached_lastUsedYear = cache['lastUsedYear']
        # 检查形状和年份是否匹配
        if cached_matrix.shape == (50, designLife + 1) and \
           cached_lastUsedYear[0] == firstYear and \
           cached_lastUsedYear[1] == lastYear:
            use_cached = True
            randomSeedMatrix = cached_matrix
            lastUsedYear = cached_lastUsedYear
            lastRandomSeed = cache['lastRandomSeed']
            if verbose:
                print('climateScrambler:: 复用缓存的随机种子矩阵')
        else:
            if verbose:
                print('climateScrambler:: 缓存不匹配，重新生成随机种子矩阵')
    else:
        if verbose:
            print('climateScrambler:: 未找到缓存文件，生成新的随机种子矩阵')

    if not use_cached:
        # 生成新的随机种子矩阵 [50 x (designLife+1)]
        # 使用均匀整数分布，范围 [firstYear, lastYear]
        rng = np.random.default_rng()  # 不固定种子，保持随机性
        randomSeedMatrix = rng.integers(firstYear, lastYear + 1, size=(50, designLife + 1))
        lastUsedYear = [firstYear, lastYear]
        lastRandomSeed = climateRandomSeed  # 仅保存，不用于生成
        # 保存到文件
        with open(seed_file, 'wb') as f:
            pickle.dump({
                'randomSeedMatrix': randomSeedMatrix,
                'lastUsedYear': lastUsedYear,
                'lastRandomSeed': lastRandomSeed
            }, f)
        if verbose:
            print('climateScrambler:: 随机种子矩阵已保存')

    # 3. 根据 climateRandomSeed 选择一行作为 randomYears（注意 MATLAB 索引从 1 开始）
    idx = climateRandomSeed - 1
    randomYears = randomSeedMatrix[idx, :]  # 长度为 designLife+1

    if verbose:
        print(f'climateScrambler:: randomYears = {randomYears}')

    # 4. 构建位置索引 position 和设计年份 designYear
    position = []
    designYear = []
    open_year = dateOpenToTraffic.year

    for k, yr in enumerate(randomYears):
        # 查找原始记录中所有年份等于 yr 的位置
        pos = np.where(years == yr)[0]
        if len(pos) == 0:
            # 小修补：若当前年份缺失，尝试使用相邻年份
            if k < len(randomYears) - 1:
                pos = np.where(years == randomYears[k+1])[0]
            else:
                pos = np.where(years == randomYears[k-1])[0]
        position.extend(pos)
        # 设计年份 = 通车年份 + k
        cur_design_year = open_year + k
        designYear.extend([cur_design_year] * len(pos))

    position = np.array(position, dtype=int)
    designYear = np.array(designYear)

    if verbose:
        print(f'climateScrambler:: 共选取 {len(position)} 个时间点')

    # 5. 根据位置提取变量并调整时间戳的年份
    orig_timestamps = timestamp[position]   # 原始时间戳（保留月日时分）
    # 构造新的时间戳，年份替换为 designYear
    new_timestamps = []
    for ts, yr in zip(orig_timestamps, designYear):
        # 替换年份，保留原有月日时分秒等信息
        if isinstance(ts, pd.Timestamp):
            new_ts = ts.replace(year=yr)
        else:  # datetime
            new_ts = ts.replace(year=yr)
        new_timestamps.append(new_ts)

    new_timestamps = np.array(new_timestamps)
    temp_sim = temp[position]
    hum_sim = hum[position]
    wspd_sim = wspd[position]
    rain_sim = rain[position]
    srad_sim = srad[position]

    # 6. 删除通车日期之前的数据
    # 将 dateOpenToTraffic 转为统一的 Timestamp 进行比较
    if not isinstance(dateOpenToTraffic, (pd.Timestamp, datetime)):
        dateOpenToTraffic = pd.to_datetime(dateOpenToTraffic)
    keep_mask = new_timestamps >= dateOpenToTraffic
    if verbose:
        removed = np.sum(~keep_mask)
        print(f'climateScrambler:: 移除 {removed} 个早于通车日期的记录')

    final_timestamp = new_timestamps[keep_mask]
    final_temp = temp_sim[keep_mask]
    final_hum = hum_sim[keep_mask]
    final_wspd = wspd_sim[keep_mask]
    final_rain = rain_sim[keep_mask]
    final_srad = srad_sim[keep_mask]

    # 7. 组合输出矩阵
    # 为保持与 MATLAB 类似的结构，将时间戳转换为 numpy datetime64 类型
    final_timestamp = np.array(final_timestamp, dtype='datetime64')
    climateMatrix = np.column_stack((
        final_timestamp,
        final_temp,
        final_hum,
        final_wspd,
        final_rain,
        final_srad
    ))

    if verbose:
        print('climateScrambler:: 模拟完成，输出矩阵形状', climateMatrix.shape)

    return climateMatrix