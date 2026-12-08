# wheelFootprint.py
import numpy as np

def wheelFootprint(axleWeights, axleWheelCount, tirePressure):
    """
    计算属于特定轴类型的每个车轮的当量接触面半径。
    假设车轮接触面为等效圆形形状。
    
    输入参数:
        axleWeights: 轴类别中的重量向量[吨]
        tirePressure: 每个车轮的轮胎压力[PSI]
        axleWheelCount: 轴上的车轮总数（两侧都算）
        
    输出参数:
        a: 等效圆形接触面的半径[cm]，与"axleWeights"大小相同的向量
        注意：此函数要求"axleWeights"中包含的所有轴重具有相同的车轮数！
    """
    
    # 0 - 将轴重从吨转换为磅，以便与PSI单位的轮胎压力相除
    # 1吨(公制) = 1000kgf = 2204.623磅
    axleWeights = axleWeights * 2204.623
    
    # 1 - 计算每个车轮的接触面积
    # (假设所有车轮压力相同，载荷均匀分配到每个车轮)
    contactArea = (1 / axleWheelCount) * (axleWeights / tirePressure)
    
    # 2 - 计算等效接触半径"a"
    a = np.sqrt(contactArea / np.pi)
    
    # 2b - 将a转换为厘米[上述结果为英寸]
    a = a * 2.54
    
    return a
