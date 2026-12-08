# trafficToAxes.py
import numpy as np

def trafficToAxes(designTraffic, loadPercentage, trafficAxleLoadCat):
    """
    将按类别的设计交通量转换为轴次计数，汇总所有类别的轴次。
    
    输出参数:
        singleL, single6, single10, tandems, tandem10, tandem14, tridem: 
        列向量，包含每种轴类型的每小时通过次数
    """
    
    n, vehCats = designTraffic.shape
    
    # 1 - 变量初始化
    # 导入轴重范围
    from axlesWeights import (axlesSingleLWeights, axlesSingle6Weights, 
                              axlesSingle10Weights, axlesTandem10Weights, 
                              axlesTandem14Weights, axlesTandemWeights, 
                              axlesTridemWeights)
    
    # 获取载荷范围的长度
    nsl = len(axlesSingleLWeights)
    ns6 = len(axlesSingle6Weights)
    ns10 = len(axlesSingle10Weights)
    nt10 = len(axlesTandem10Weights)
    nt14 = len(axlesTandem14Weights)
    nt = len(axlesTandemWeights)
    ntr = len(axlesTridemWeights)
    
    singleL = np.zeros((n, nsl))
    single6 = np.zeros((n, ns6))
    single10 = np.zeros((n, ns10))
    tandems = np.zeros((n, nt))
    tandem10 = np.zeros((n, nt10))
    tandem14 = np.zeros((n, nt14))
    tridem = np.zeros((n, ntr))
    
    # 2 - 填充输出变量。按列进行，汇总所有时间的交通量！
    for k in range(vehCats):
        # A - 获取第k类车辆的轴数据
        percentages = loadPercentage[4*k:4*k+4]  # 空载/部分装载/满载/超载车辆的百分比
        weightUL = trafficAxleLoadCat[4*k, :]    # 空载车辆的轴重
        weightPL = trafficAxleLoadCat[4*k+1, :]  # 部分装载车辆的轴重
        weightFL = trafficAxleLoadCat[4*k+2, :]  # 满载车辆的轴重
        weightOL = trafficAxleLoadCat[4*k+3, :]  # 超载车辆的轴重
        
        # B - 分类轴
        # 轴重表的列：
        # 1-2: 轻量单轴 // 3 - 单轮重单轴 // 4-7 双轮重单轴 // 8 - 单轮双联轴 // 
        # 9 - 非均匀双联轴 // 10-12 - 双轮双联轴 // 13 - 三联轴（假设均匀）
        
        # 按重量范围分类的第k类车辆设计交通量
        trafficCatK = np.column_stack([
            designTraffic[:, k] * percentages[0],
            designTraffic[:, k] * percentages[1],
            designTraffic[:, k] * percentages[2],
            designTraffic[:, k] * percentages[3]
        ])
        
        # 处理空载车辆
        process_axle_load(singleL, single6, single10, tandems, tandem10, 
                         tandem14, tridem, weightUL, trafficCatK[:, 0], 
                         axlesSingleLWeights, axlesSingle6Weights, 
                         axlesSingle10Weights, axlesTandem10Weights, 
                         axlesTandem14Weights, axlesTandemWeights, 
                         axlesTridemWeights)
        
        # 处理部分装载车辆
        process_axle_load(singleL, single6, single10, tandems, tandem10, 
                         tandem14, tridem, weightPL, trafficCatK[:, 1], 
                         axlesSingleLWeights, axlesSingle6Weights, 
                         axlesSingle10Weights, axlesTandem10Weights, 
                         axlesTandem14Weights, axlesTandemWeights, 
                         axlesTridemWeights)
        
        # 处理满载车辆
        process_axle_load(singleL, single6, single10, tandems, tandem10, 
                         tandem14, tridem, weightFL, trafficCatK[:, 2], 
                         axlesSingleLWeights, axlesSingle6Weights, 
                         axlesSingle10Weights, axlesTandem10Weights, 
                         axlesTandem14Weights, axlesTandemWeights, 
                         axlesTridemWeights)
        
        # 处理超载车辆
        process_axle_load(singleL, single6, single10, tandems, tandem10, 
                         tandem14, tridem, weightOL, trafficCatK[:, 3], 
                         axlesSingleLWeights, axlesSingle6Weights, 
                         axlesSingle10Weights, axlesTandem10Weights, 
                         axlesTandem14Weights, axlesTandemWeights, 
                         axlesTridemWeights)
    
    return singleL, single6, single10, tandems, tandem10, tandem14, tridem


def process_axle_load(singleL, single6, single10, tandems, tandem10, tandem14, 
                     tridem, weight, trafficCol, axlesSingleLWeights, 
                     axlesSingle6Weights, axlesSingle10Weights, 
                     axlesTandem10Weights, axlesTandem14Weights, 
                     axlesTandemWeights, axlesTridemWeights):
    """
    辅助函数：处理特定载荷状态的轴分配
    """
    whatAxleIHave = np.where(weight != 0)[0]  # 非零值表示存在的轴类型
    
    for j in range(len(whatAxleIHave)):
        axleType = whatAxleIHave[j]
        whatWeight = weight[axleType]  # 轴重
        
        # Python索引从0开始，MATLAB索引从1开始
        # 调整轴类型编码以匹配MATLAB代码
        if axleType in [0, 1]:  # 轴是轻量单轴
            targetColumn = np.where(axlesSingleLWeights == whatWeight)[0]
            if len(targetColumn) > 0:
                singleL[:, targetColumn[0]] += trafficCol
        elif axleType == 2:  # 轴是单轮重单轴（法定载荷6吨）
            targetColumn = np.where(axlesSingle6Weights == whatWeight)[0]
            if len(targetColumn) > 0:
                single6[:, targetColumn[0]] += trafficCol
        elif axleType in [3, 4, 5, 6]:  # 轴是双轮重单轴（法定载荷10.5吨）
            targetColumn = np.where(axlesSingle10Weights == whatWeight)[0]
            if len(targetColumn) > 0:
                single10[:, targetColumn[0]] += trafficCol
        elif axleType == 7:  # 轴是单轮重双联轴（法定载荷10吨）
            targetColumn = np.where(axlesTandem10Weights == whatWeight)[0]
            if len(targetColumn) > 0:
                tandem10[:, targetColumn[0]] += trafficCol
        elif axleType == 8:  # 轴是非均匀重双联轴（法定载荷14吨）
            targetColumn = np.where(axlesTandem14Weights == whatWeight)[0]
            if len(targetColumn) > 0:
                tandem14[:, targetColumn[0]] += trafficCol
        elif axleType in [9, 10, 11]:  # 轴是双轮重双联轴（法定载荷18吨）
            targetColumn = np.where(axlesTandemWeights == whatWeight)[0]
            if len(targetColumn) > 0:
                tandems[:, targetColumn[0]] += trafficCol
        else:  # axleType == 12, 轴是双轮重三联轴（法定载荷22/25.5吨）
            targetColumn = np.where(axlesTridemWeights == whatWeight)[0]
            if len(targetColumn) > 0:
                tridem[:, targetColumn[0]] += trafficCol
