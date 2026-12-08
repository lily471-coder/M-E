# trafficSimulator.py
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def trafficSimulator(timestamp, AADTBaseYear, AADTGrowthRate, 
                     AADTMonthlyDistr, AADTDailyDistr, AADTHourlyDistr):
    """
    计算路面设计期内的总车辆数
    
    输出参数:
        designTraffic: 矩阵，大小为[时间戳数量 x 车辆类别数]，包含每类车辆的12小时交通量
        designAADT: 矩阵，大小为(1+车辆类别数 x 设计年数)，包含每年的AADT
    """
    
    # 1 - 初始化输出
    numVehicleCats = len(AADTBaseYear)
    n = len(timestamp)
    
    designTraffic = np.zeros((n, numVehicleCats))
    
    # 获取起始年份和结束年份
    if isinstance(timestamp[0], (datetime, pd.Timestamp)):
        initialYear = timestamp[0].year
        lastYear = timestamp[-1].year
    else:
        # 假设timestamp是datetime对象列表
        initialYear = timestamp[0].year
        lastYear = timestamp[-1].year
    
    # 2 - 对AADT应用年增长率以获得未来交通量
    auxTime = list(range(initialYear, lastYear + 1))
    nAT = len(auxTime)
    
    auxAADT = np.zeros((numVehicleCats, nAT))
    auxAADT[:, 0] = AADTBaseYear
    
    # auxAADT存储增长的交通量（沿auxTime使用）
    for k in range(1, nAT):
        auxAADT[:, k] = auxAADT[:, k-1] * (1 + AADTGrowthRate)
    
    # 3 - 扫描时间戳向量以获取每类车辆的每小时交通量
    for k in range(n):
        current_time = timestamp[k]
        
        # 提取日期信息
        if isinstance(current_time, (datetime, pd.Timestamp)):
            year = current_time.year
            month = current_time.month
            day = current_time.day
            hour = current_time.hour
            # 获取星期几 (0=周一, 6=周日)
            weekday_num = current_time.weekday()  # Python中周一为0，周日为6
            # 转换为MATLAB格式 (1=周日, 7=周六)
            whatDayIsIt = weekday_num + 2 if weekday_num < 5 else weekday_num - 5
        else:
            # 假设已经是分解的时间
            year = current_time[0]
            month = current_time[1]
            day = current_time[2]
            hour = current_time[3]
            # 这里需要计算星期几，简化处理
            whatDayIsIt = 1  # 默认为周日
        
        # 定位使用哪一年的AADT
        locateTPDA = auxTime.index(year)
        TPDA = auxAADT[:, locateTPDA]  # 获取该年每类车辆的AADT
        
        # 获取月校正因子
        thisMonthFactor = AADTMonthlyDistr[:, month-1]  # Python索引从0开始
        
        # 获取日校正因子
        thisDayFactor = AADTDailyDistr[:, whatDayIsIt-1]  # 调整索引
        
        if hour == 6:  # 汇总当天深夜交通量和前一天的夜间交通量
            if k > 0:
                prev_time = timestamp[k-1]
                if isinstance(prev_time, (datetime, pd.Timestamp)):
                    prev_month = prev_time.month
                    prev_weekday = prev_time.weekday()
                    whatDayWasYest = prev_weekday + 2 if prev_weekday < 5 else prev_weekday - 5
                else:
                    prev_month = prev_time[1]
                    whatDayWasYest = 1  # 默认
            else:
                # 前一天
                prev_month = month
                whatDayWasYest = whatDayIsIt - 1 if whatDayIsIt > 1 else 7
            
            thisHourFactor = AADTHourlyDistr[:, 0]  # 当天深夜小时因子
            thisHourFactor2 = AADTHourlyDistr[:, 2]  # 前一天夜间小时因子
            
            # 前一天的月校正因子
            thisMonthFactor2 = AADTMonthlyDistr[:, prev_month-1]
            
            # 前一天的日校正因子
            thisDayFactor2 = AADTDailyDistr[:, whatDayWasYest-1]
            
            # 计算该小时交通量
            trafficThisHour = (TPDA * thisMonthFactor * thisDayFactor * thisHourFactor / 100 + 
                              TPDA * thisMonthFactor2 * thisDayFactor2 * thisHourFactor2 / 100)
        
        else:  # 只需汇总白天交通量
            thisHourFactor = AADTHourlyDistr[:, 1]  # 白天小时因子
            trafficThisHour = TPDA * thisMonthFactor * thisDayFactor * thisHourFactor / 100
        
        designTraffic[k, :] = trafficThisHour
    
    # 构建designAADT
    designAADT = np.vstack([auxTime, auxAADT])
    
    return designTraffic, designAADT
