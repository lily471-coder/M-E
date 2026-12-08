import numpy as np
# axlesWeights.py
"""
轴重按轴类别分类
主代码和trafficToAxes函数使用的辅助脚本
"""

# 轴重，单位：吨！
axlesSingleLWeights = np.arange(0.5, 2.5, 0.5)   # 轻量单轴重量
axlesSingle6Weights = np.arange(4, 9.5, 0.5)     # 6吨单轴重量
axlesSingle10Weights = np.arange(8, 13.5, 0.5)   # 10吨单轴重量
axlesTandem10Weights = np.arange(8, 15, 1)       # 10吨双联轴重量
axlesTandem14Weights = np.arange(9, 18, 1)       # 14吨双联轴重量
axlesTandemWeights = np.arange(12, 23, 1)        # 标准双联轴重量
axlesTridemWeights = np.arange(16, 31, 1)        # 三联轴重量
