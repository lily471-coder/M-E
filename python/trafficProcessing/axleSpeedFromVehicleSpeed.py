# axleSpeedFromVehicleSpeed.py
import numpy as np

def axleSpeedFromVehicleSpeed(AADTSpeed):
    """
    根据不同类型车辆的速度估计每种轴类型的平均速度。
    
    输入参数:
        AADTSpeed: 车辆类型的平均速度向量（列向量）
        
    输出参数:
        speedByAxle: 包含每种轴类别平均速度的向量
                     [轻量单轴 / 6吨单轴 / 10吨单轴 / 18吨双联轴 / 
                      10吨双联轴 / 14吨双联轴 / 22/25吨三联轴]
    """
    speedByAxle = np.zeros(7)
    
    # 轻量单轴速度（仅小汽车）
    speedByAxle[0] = AADTSpeed[0]
    
    # 6吨单轴速度（条目 2,3,5,6,8:end）注意：Python索引从0开始
    indices = [1, 2, 4, 5] + list(range(7, len(AADTSpeed)))
    speedByAxle[1] = np.mean(AADTSpeed[indices])
    
    # 10吨单轴速度（条目 2,5,8,9,10,11,12,13,15,16,18,19,20,21,22）
    indices = [1, 4, 7, 8, 9, 10, 11, 12, 14, 15, 17, 18, 19, 20, 21]
    # 确保索引在有效范围内
    indices = [i for i in indices if i < len(AADTSpeed)]
    speedByAxle[2] = np.mean(AADTSpeed[indices])
    
    # 18吨双联轴速度（条目 6,7,9,10,14,15,16,17,18,19,20,22,23）
    indices = [5, 6, 8, 9, 13, 14, 15, 16, 17, 18, 19, 21, 22]
    indices = [i for i in indices if i < len(AADTSpeed)]
    speedByAxle[3] = np.mean(AADTSpeed[indices])
    
    # 10吨双联轴速度（条目 4,7）
    indices = [3, 6]
    indices = [i for i in indices if i < len(AADTSpeed)]
    speedByAxle[4] = np.mean(AADTSpeed[indices])
    
    # 14吨双联轴速度（条目 3-4）
    indices = [2, 3]
    indices = [i for i in indices if i < len(AADTSpeed)]
    speedByAxle[5] = np.mean(AADTSpeed[indices])
    
    # 三联轴速度（条目 13,17）
    indices = [12, 16]
    indices = [i for i in indices if i < len(AADTSpeed)]
    speedByAxle[6] = np.mean(AADTSpeed[indices])
    
    return speedByAxle
