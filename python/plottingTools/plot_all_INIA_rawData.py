# plot_all_INIA_rawData.py
import os
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import scipy.io as sio

# 加载数据的辅助函数
def load_INIA_data():
    """Load INIA climate data from .mat file"""
    try:
        data = sio.loadmat('../dataFiles/INIAClimate.mat')
        return data
    except Exception as e:
        print(f"Error loading INIA data: {e}")
        return None

# 检查数据是否已加载
def plot_INIA_climate():
    """Plot INIA climate data from multiple stations"""
    
    # 尝试加载数据
    try:
        data = load_INIA_data()
        if data is None:
            print("Failed to load INIA data")
            return False
    except Exception as e:
        print(f"Error: {e}")
        return False
    
    # 定义站点列表
    stations = [
        ('INIA_LE', 'Inia La Estanzuela'),
        ('INIA_LB', 'Inia Las Brujas'),
        ('INIA_Dur', 'Inia Durazno'),
        ('INIA_Gle', 'Inia Glencoe'),
        ('INIA_Tbo', 'Inia Tacuarambo'),
        ('INIA_SG', 'Inia Salto Grande'),
        ('INIA_33', 'Inia Treinta y Tres'),
        ('INIA_RO', 'Inia Rocha')
    ]
    
    # 为每个站点绘图
    for station_var, station_name in stations:
        if station_var in data:
            print(f'Plotting {station_name}, press Enter to continue...')
            input()
            
            # 提取数据
            station_data = data[station_var]
            if len(station_data.shape) > 1 and station_data.shape[1] > 0:
                # 假设数据在第一个元素中
                station_info = station_data[0, 0]
                
                # 提取各个变量
                timestamp = station_info['timestamp'].flatten()
                temp = station_info['temp'].flatten()
                hum = station_info['hum'].flatten()
                wspd = station_info['wspd'].flatten()
                srad = station_info['srad'].flatten()
                rain = station_info['rain'].flatten()
                
                # 调用绘图函数
                plot_climate_variables(timestamp, temp, hum, wspd, srad, rain, station_name)
            else:
                print(f"Warning: No data found for {station_name}")
    
    print('Completed')
    plt.show()
    return True

# plotClimateVariables.py
def plot_climate_variables(timestamp, temp, hum, wspd, srad, rain, title_suffix=""):
    """
    Plot climate variables time series
    
    Parameters:
    timestamp: datetime array or numeric timestamps
    temp: temperature array
    hum: humidity array
    wspd: wind speed array
    srad: solar radiation array
    rain: rainfall array
    title_suffix: additional title text
    """
    
    # 转换时间戳为datetime对象
    if isinstance(timestamp[0], (int, float, np.number)):
        # 假设是MATLAB的datenum格式
        dates = [datetime.fromordinal(int(t)) + 
                (datetime.fromordinal(0).replace(year=1, month=1, day=1) - 
                 datetime.fromordinal(1)) + 
                (t % 1) for t in timestamp]
    else:
        dates = timestamp
    
    # 创建子图
    fig, axes = plt.subplots(5, 1, figsize=(12, 15))
    
    # 1. 温度图
    axes[0].plot(dates, temp, 'r-.', linewidth=1)
    axes[0].grid(True)
    axes[0].set_xlabel('Date')
    axes[0].set_ylabel('Air Temperature [°C]')
    axes[0].set_title(f'Air Temperature {title_suffix}')
    axes[0].legend(['Air Temperature'])
    
    # 2. 湿度图
    axes[1].plot(dates, hum, 'b-.', linewidth=1)
    axes[1].grid(True)
    axes[1].set_xlabel('Date')
    axes[1].set_ylabel('Humidity [%]')
    axes[1].set_title(f'Air Humidity {title_suffix}')
    axes[1].legend(['Humidity [%]'])
    
    # 3. 风速图
    axes[2].plot(dates, wspd, 'k-.', linewidth=1)
    axes[2].grid(True)
    axes[2].set_xlabel('Date')
    axes[2].set_ylabel('Wind Speed [m/s]')
    axes[2].set_title(f'Wind Speed {title_suffix}')
    axes[2].legend(['Wind [m/s]'])
    
    # 4. 降雨图
    axes[3].plot(dates, rain, 'b--', linewidth=1)
    axes[3].grid(True)
    axes[3].set_xlabel('Date')
    axes[3].set_ylabel('Rainfall [mm]')
    axes[3].set_title(f'Rainfall {title_suffix}')
    axes[3].legend(['Rain [mm]'])
    
    # 5. 太阳辐射图
    color = np.random.rand(3)
    axes[4].plot(dates, srad, color=color, linewidth=1)
    axes[4].grid(True)
    axes[4].set_xlabel('Date')
    axes[4].set_ylabel('Avg. Sun Net Radiation [Watt/m²]')
    axes[4].set_title(f'Average Solar Net Radiation {title_suffix}')
    axes[4].legend(['SRad Net [Watt/m²]'])
    
    plt.tight_layout()
    return True

# plotTemperature.py / plotHMATemperature.py
def plot_hma_temperature(timestamp, air_temp, asph_temp, title="AC layers temperature"):
    """
    Plot HMA layers temperature time series
    
    Parameters:
    timestamp: datetime array
    air_temp: air temperature series
    asph_temp: asphalt temperature matrix (n_samples x n_layers)
    title: plot title
    """
    
    # 转换时间戳
    if isinstance(timestamp[0], (int, float, np.number)):
        dates = [datetime.fromordinal(int(t)) + 
                (datetime.fromordinal(0).replace(year=1, month=1, day=1) - 
                 datetime.fromordinal(1)) + 
                (t % 1) for t in timestamp]
    else:
        dates = timestamp
    
    plt.figure(figsize=(12, 6))
    
    # 绘制空气温度
    plt.plot(dates, air_temp, 'r-.', label='Air Temperature')
    
    # 绘制沥青层温度
    n_layers = asph_temp.shape[1] if len(asph_temp.shape) > 1 else 1
    
    if n_layers == 1:
        asph_temp = asph_temp.reshape(-1, 1)
    
    legend_strings = ['Air Temperature']
    
    for k in range(n_layers):
        color = np.random.rand(3)
        plt.plot(dates, asph_temp[:, k], color=color, 
                label=f'HMA Layer {k+1} temperature')
        legend_strings.append(f'HMA Layer {k+1} temperature')
    
    plt.grid(True)
    plt.xlabel('Date')
    plt.ylabel('Temperature [°C]')
    plt.title(title)
    plt.legend(legend_strings)
    
    return True

# plotAlligator.py
def plot_alligator(timestamp, alligator_crack, top_down_crack=None):
    """
    Plot alligator cracking and top-down cracking
    
    Parameters:
    timestamp: datetime array
    alligator_crack: alligator cracking matrix (n_samples x n_layers)
    top_down_crack: top-down cracking vector (optional)
    """
    
    # 转换时间戳
    if isinstance(timestamp[0], (int, float, np.number)):
        dates = [datetime.fromordinal(int(t)) + 
                (datetime.fromordinal(0).replace(year=1, month=1, day=1) - 
                 datetime.fromordinal(1)) + 
                (t % 1) for t in timestamp]
    else:
        dates = timestamp
    
    # 检查数据是否为NaN
    auu = np.isnan(alligator_crack[:, -1])
    
    # 图1: 鳄鱼裂缝
    plt.figure(43, figsize=(12, 6))
    
    if not auu[-1]:
        n_layers = alligator_crack.shape[1]
        legend_strings = []
        
        for i in range(n_layers):
            color = 'b' if i == 0 else np.random.rand(3)
            plt.plot(dates, np.real(alligator_crack[:, i]), 
                    color=color, linewidth=2)
            legend_strings.append(f'Cracking asph. lyr. {i+1}')
        
        plt.legend(legend_strings)
        plot_success = 1
    else:
        plt.plot(dates, np.zeros_like(timestamp), 'b', linewidth=2)
        plot_success = 0
    
    plt.grid(True)
    plt.xlabel('Date')
    plt.ylabel('Alligator cracking [% lane area]')
    plt.title('Alligator cracking - all asphalt layers')
    
    # 图2: 顶部向下裂缝（如果提供）
    if top_down_crack is not None:
        plt.figure(44, figsize=(12, 6))
        
        if not auu[-1]:
            plt.plot(dates, np.real(top_down_crack[:, 0]), 'b', linewidth=2)
            plt.legend(['Cracking asph. lyr. 1'])
        else:
            plt.plot(dates, np.zeros_like(timestamp), 'b', linewidth=2)
        
        plt.grid(True)
        plt.xlabel('Date')
        plt.ylabel('Top-Down cracking [m/km]')
        plt.title('Top-Down cracking')
    
    return plot_success

# plotIRIPSI.py
def plot_iri_psi(timestamp, iri, psi):
    """
    Plot IRI and PSI predictions
    
    Parameters:
    timestamp: datetime array
    iri: International Roughness Index
    psi: Present Serviceability Index
    """
    
    # 转换时间戳
    if isinstance(timestamp[0], (int, float, np.number)):
        dates = [datetime.fromordinal(int(t)) + 
                (datetime.fromordinal(0).replace(year=1, month=1, day=1) - 
                 datetime.fromordinal(1)) + 
                (t % 1) for t in timestamp]
    else:
        dates = timestamp
    
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # IRI (左侧y轴)
    color = 'b'
    ax1.set_xlabel('Date')
    ax1.set_ylabel('IRI [m/km]', color=color)
    ax1.plot(dates, np.real(iri), color=color, linewidth=2)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True)
    
    # PSI (右侧y轴)
    ax2 = ax1.twinx()
    color = 'r'
    ax2.set_ylabel('PSI [dimensionless]', color=color)
    ax2.plot(dates, np.real(psi), color=color, linewidth=2)
    ax2.tick_params(axis='y', labelcolor=color)
    
    # 图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, ['IRI', 'PSI'])
    
    plt.title('Predicted IRI and PSI')
    return True

# plotMR.py
def plot_mr(timestamp, mr_matrix):
    """
    Plot resilient modulus time series for granular materials and subgrade
    
    Parameters:
    timestamp: datetime array
    mr_matrix: resilient modulus matrix (n_samples x n_layers)
    """
    
    # 转换时间戳
    if isinstance(timestamp[0], (int, float, np.number)):
        dates = [datetime.fromordinal(int(t)) + 
                (datetime.fromordinal(0).replace(year=1, month=1, day=1) - 
                 datetime.fromordinal(1)) + 
                (t % 1) for t in timestamp]
    else:
        dates = timestamp
    
    plt.figure(34, figsize=(12, 6))
    
    n_layers = mr_matrix.shape[1] if len(mr_matrix.shape) > 1 else 1
    
    if n_layers == 1:
        mr_matrix = mr_matrix.reshape(-1, 1)
    
    legend_strings = []
    
    for k in range(n_layers):
        color = 'r-.' if k == 0 else np.random.rand(3)
        plt.plot(dates, mr_matrix[:, k], color=color if isinstance(color, str) else color)
        
        if k < n_layers - 1:
            legend_strings.append(f'Granular layer {k+1}')
        else:
            legend_strings.append('Subgrade')
    
    plt.grid(True)
    plt.xlabel('Date')
    plt.ylabel('Resilient Modulus [PSI]')
    plt.title('Granular layers and subgrade resilient Modulus')
    plt.legend(legend_strings)
    
    return True

# plotRutDepth.py
def plot_rut_depth(timestamp, rut_depth):
    """
    Plot rut depth
    
    Parameters:
    timestamp: datetime array
    rut_depth: rut depth matrix (n_samples x n_layers) in meters
    """
    
    # 转换时间戳
    if isinstance(timestamp[0], (int, float, np.number)):
        dates = [datetime.fromordinal(int(t)) + 
                (datetime.fromordinal(0).replace(year=1, month=1, day=1) - 
                 datetime.fromordinal(1)) + 
                (t % 1) for t in timestamp]
    else:
        dates = timestamp
    
    # 转换为毫米
    rut_depth_mm = rut_depth * 1000
    
    # 检查数据是否为NaN
    auu = np.isnan(rut_depth_mm[:, -1])
    
    if not auu[-1]:
        # 图1: 总车辙深度
        plt.figure(41, figsize=(12, 6))
        plt.plot(dates, rut_depth_mm[:, -1], 'k', linewidth=2)
        plt.grid(True)
        plt.xlabel('Date')
        plt.ylabel('Total rut depth [mm]')
        plt.title('Depth of rut - sum of all layers')
        
        # 图2: 各层车辙深度
        plt.figure(42, figsize=(12, 6))
        n_layers = rut_depth_mm.shape[1]
        
        legend_strings = ['Total Rut Depth']
        plt.plot(dates, rut_depth_mm[:, -1], 'k', linewidth=2)
        
        for i in range(n_layers - 1):
            color = np.random.rand(3)
            plt.plot(dates, rut_depth_mm[:, i], color=color, linewidth=2)
            
            if i < n_layers - 2:
                legend_strings.append(f'Rut depth at layer {i+1}')
            else:
                legend_strings.append(f'Rut depth at the sub-grade')
        
        plt.grid(True)
        plt.xlabel('Date')
        plt.ylabel('Rut depth [mm]')
        plt.title('Depth of rut - all layers combined')
        plt.legend(legend_strings)
        
        plot_success = 1
    else:
        plt.figure(41, figsize=(12, 6))
        plt.plot(dates, np.zeros_like(timestamp), 'b', linewidth=2)
        plt.grid(True)
        plt.xlabel('Date')
        plt.ylabel('Total rut depth [mm]')
        plt.title('Depth of rut - sum of all layers')
        
        plot_success = 0
    
    return plot_success

# plotSoilHydraulics.py
def plot_soil_hydraulics(timestamp, rain, soil_moisture_matrix, 
                        surface_infiltration, surface_runoff):
    """
    Plot soil moisture and hydraulics
    
    Parameters:
    timestamp: datetime array
    rain: rainfall array
    soil_moisture_matrix: soil moisture matrix (n_samples x n_layers)
    surface_infiltration: surface infiltration array
    surface_runoff: surface runoff array
    """
    
    # 转换时间戳
    if isinstance(timestamp[0], (int, float, np.number)):
        dates = [datetime.fromordinal(int(t)) + 
                (datetime.fromordinal(0).replace(year=1, month=1, day=1) - 
                 datetime.fromordinal(1)) + 
                (t % 1) for t in timestamp]
    else:
        dates = timestamp
    
    # 图1: 降雨、渗透和径流
    plt.figure(32, figsize=(12, 6))
    plt.plot(dates, rain, 'b', linewidth=2, label='Rainfall')
    plt.plot(dates, np.real(surface_infiltration), color=[0.60, 0.33, 0.45], 
            linewidth=2, label='Infiltration')
    plt.plot(dates, np.real(surface_runoff), 'k', linewidth=2, label='Surface Runoff')
    
    plt.grid(True)
    plt.xlabel('Date')
    plt.ylabel('Runoff [mm/12h]')
    plt.title('Rainfall and infiltration')
    plt.legend()
    
    # 图2: 降雨和土层湿度
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # 降雨 (左侧y轴)
    color = 'b'
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Rainfall [mm]', color=color)
    ax1.plot(dates, rain, color=color, linewidth=2)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True)
    
    # 土层湿度 (右侧y轴)
    ax2 = ax1.twinx()
    ax2.set_ylabel('Vol. moisture cont. [%]')
    
    n_layers = soil_moisture_matrix.shape[1] if len(soil_moisture_matrix.shape) > 1 else 1
    
    if n_layers == 1:
        soil_moisture_matrix = soil_moisture_matrix.reshape(-1, 1)
    
    legend_strings = ['Rainfall']
    
    for i in range(n_layers):
        color = np.random.rand(3)
        ax2.plot(dates, soil_moisture_matrix[:, i], color=color, linewidth=2)
        
        if i < n_layers - 1:
            legend_strings.append(f'Granular Layer {i+1} moisture')
        else:
            legend_strings.append(f'Sub-grade moisture')
    
    # 组合图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, legend_strings)
    
    plt.title('Rainfall and granular layers moisture')
    
    return True

# plotTrafficData.py
def plot_traffic_data(timestamp, aadt_matrix):
    """
    Plot traffic data by category
    
    Parameters:
    timestamp: datetime array
    aadt_matrix: AADT matrix (n_categories x n_years)
    """
    
    # 提取年份
    if isinstance(timestamp[0], (int, float, np.number)):
        dates = [datetime.fromordinal(int(t)) + 
                (datetime.fromordinal(0).replace(year=1, month=1, day=1) - 
                 datetime.fromordinal(1)) + 
                (t % 1) for t in timestamp]
        start_year = dates[0].year
        end_year = dates[-1].year
    else:
        start_year = timestamp[0].year
        end_year = timestamp[-1].year
    
    years = list(range(start_year, end_year + 1))
    
    # 图1: 详细交通分类
    plt.figure(21, figsize=(12, 6))
    
    n_categories = aadt_matrix.shape[0]
    
    for k in range(n_categories):
        color = np.random.rand(3)
        plt.plot(years, aadt_matrix[k, :], color=color)
    
    plt.grid(True)
    plt.xlabel('Year')
    plt.ylabel('AADT design lane [vehicles/year]')
    plt.title('Traffic by R103 category - design lane only')
    
    # 简化类别定义（根据MATLAB代码）
    category_labels = [
        'A11', 'O11', 'O12', 'O22', 'C11', 'C12', 'C22', 'T11S1', 
        'T11S2', 'T12S1', 'T11S11', 'C11R11', 'T11S3', 'T12S2', 
        'T11S12', 'T12S11', 'T12S3', 'C11R12', 'C12R11', 'C12R12', 
        'T11S111', 'T12S111', 'T12S2S2'
    ][:n_categories]
    
    plt.legend(category_labels)
    
    # 简化分类（5类）
    cars = aadt_matrix[0, :]
    buses = aadt_matrix[1, :] + aadt_matrix[2, :] + aadt_matrix[3, :]
    trucks_lt = aadt_matrix[4, :] + aadt_matrix[5, :]
    
    # 中型卡车
    if n_categories >= 11:
        trucks_md = (aadt_matrix[6, :] + aadt_matrix[7, :] + aadt_matrix[8, :] + 
                    aadt_matrix[9, :] + aadt_matrix[10, :])
    else:
        trucks_md = np.zeros_like(cars)
    
    # 重型卡车
    if n_categories > 11:
        trucks_hv = np.sum(aadt_matrix[11:, :], axis=0)
    else:
        trucks_hv = np.zeros_like(cars)
    
    reduced_traffic_vars = np.vstack([cars, buses, trucks_lt, trucks_md, trucks_hv])
    
    # 图2: 简化交通分类
    plt.figure(22, figsize=(12, 6))
    plt.plot(years, cars, 'r', label='Cars')
    plt.plot(years, buses, 'b', label='Buses')
    plt.plot(years, trucks_lt, color=np.random.rand(3), label='Light trucks')
    plt.plot(years, trucks_md, color=np.random.rand(3), label='Mid-size trucks')
    plt.plot(years, trucks_hv, color=np.random.rand(3), label='Heavy trucks')
    
    plt.grid(True)
    plt.xlabel('Year')
    plt.ylabel('AADT design lane [vehicles/year]')
    plt.title('Traffic by Reduced category - design lane only')
    plt.legend()
    
    return True, reduced_traffic_vars

# 主函数
if __name__ == "__main__":
    # 示例使用
    
    # 1. 绘制INIA气候数据
    print("Plotting INIA climate data...")
    # plot_INIA_climate()  # 需要实际数据文件
    
    # 2. 示例绘制气候变量
    print("\nExample: Plotting climate variables...")
    
    # 创建示例数据
    n_samples = 100
    dates_example = [datetime(2020, 1, 1) + timedelta(days=i) for i in range(n_samples)]
    temp_example = 15 + 10 * np.sin(np.linspace(0, 4*np.pi, n_samples))
    hum_example = 50 + 30 * np.sin(np.linspace(0, 2*np.pi, n_samples))
    wspd_example = 5 + 3 * np.sin(np.linspace(0, np.pi, n_samples))
    srad_example = 300 + 200 * np.sin(np.linspace(0, 2*np.pi, n_samples))
    rain_example = np.random.exponential(2, n_samples)
    
    # 绘制气候变量
    plot_climate_variables(dates_example, temp_example, hum_example, 
                          wspd_example, srad_example, rain_example, 
                          "(Example)")
    
    plt.show()
