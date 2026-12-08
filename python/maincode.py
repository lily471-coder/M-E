#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M.E. Pavement Design tool - MAIN ROUTINE (Python Version)
对应原MATLAB代码逻辑，标注所有调用外部脚本的位置
"""
import numpy as np
import pandas as pd
import datetime
import os
import shutil
import warnings
warnings.filterwarnings('ignore')

# ===================== 1. 初始化与环境检查 =====================
# 清空控制台（跨平台兼容）
os.system('cls' if os.name == 'nt' else 'clear')

# 版本信息
__version__ = "1.0"
__release_date__ = "2019-09-16"

# 打印启动信息
print("Starting PRODUCT-ONE M.E PAVEMENT DESIGN TOOL (Python Version)")

# ---------------------- 调用外部脚本：完整性检查 ----------------------
# 原MATLAB: run integrityCheck.m
# 此处标注：需实现 integrity_check.py 脚本，功能包括：
# 1. 检查输入文件是否存在 2. 添加脚本路径 3. 检查依赖库（如openpyxl/xlsxwriter）
print("Running code integrity check...")
import integrity_check  # 需自行实现该脚本
integrity_check.run_check()  # 完整性检查主函数
is_this_octave = False  # Python环境无需区分Octave/MATLAB，固定为False
run_verbose = True  # 冗余输出开关（可由配置文件读取）

# 读取用户输入的Excel文件名
while True:
    try:
        data_import = input('Specify the name of the XLS/XLSX file to read the inputs from: ')
        if os.path.exists(data_import):
            break
        else:
            print(f"Error: File {data_import} not found! Please re-enter.")
    except Exception as e:
        print(f"Input error: {e}, please re-enter.")

# ===================== 2. 配置与基础数据读取 =====================
print("Starting design problem data import...")

# ---------------------- 调用外部脚本：基础数据导入 ----------------------
# 原MATLAB: run mainDataImportOCT.m / mainDataImportXLS.m
# 此处标注：需实现 main_data_import.py 脚本，功能：
# 读取Excel中的项目位置、路面结构、子路基、气候等级等基础配置
import main_data_import
pave_level_input, climate_level1, loc_x, loc_y, design_life, save_data_name, create_figures = main_data_import.import_base_data(data_import)
# 临时赋值（需替换为实际读取值）
pave_level_input = 1
climate_level1 = True
loc_x, loc_y = -70.6, -33.4  # 示例坐标（智利INIA数据库）
design_life = 20  # 设计寿命（年）
save_data_name = "pavement_design_result"
create_figures = [1,1,1,1,0]  # 绘图开关：[气候,交通,材料,损坏,预留]

# ---------------------- 调用外部脚本：交通数据导入 ----------------------
# 原MATLAB: run trafficDataImporterOCT.m / trafficDataImporterXLS.m
# 此处标注：需实现 traffic_data_importer.py 脚本，功能：
# 读取Excel中的交通量、轴载分布等数据
print("Importing traffic and weight data..." if run_verbose else "")
# import traffic_data_importer
# AADT_base_year, AADT_growth_rate, AADT_monthly_distr, AADT_daily_distr, AADT_hourly_distr, traffic_load_perc, traffic_axle_load = traffic_data_importer.import_traffic_data(data_import)
# 临时赋值
AADT_base_year = 2020
AADT_growth_rate = 0.03
AADT_monthly_distr = np.ones(12)/12  # 月度分布均匀
AADT_daily_distr = np.ones(24)/24    # 日分布均匀
AADT_hourly_distr = np.ones(24)/24   # 小时分布均匀
traffic_load_perc = np.array([0.1,0.2,0.15,0.25,0.1,0.1,0.1])  # 轴型占比
traffic_axle_load = np.array([2,6,10.5,18,10,14,25])  # 轴载（吨）

print("Input data imported successfully")

# ---------------------- 调用外部脚本：轴载范围定义 ----------------------
# 原MATLAB: run 'axlesWeights.m' (位于/trafficProcessing)
# 此处标注：需实现 traffic_processing/axles_weights.py 脚本，功能：
# 定义各类型轴的荷载范围向量
# from traffic_processing import axles_weights
# axles_single_L_weights, axles_single6_weights, axles_single10_weights, axles_tandem_weights, axles_tandem10_weights, axles_tandem14_weights, axles_tridem_weights = axles_weights.get_axle_weights()
# 临时赋值
axles_single_L_weights = np.array([1,2,3])
axles_single6_weights = np.array([5,6,7])
axles_single10_weights = np.array([10,10.5,11])
axles_tandem_weights = np.array([17,18,19])
axles_tandem10_weights = np.array([9,10,11])
axles_tandem14_weights = np.array([13,14,15])
axles_tridem_weights = np.array([24,25,26])

# ===================== 3. 材料参数初始化 =====================
# ---------------------- 调用外部脚本：材料参数读取 ----------------------
# 原MATLAB: run 'materialsParametersLvl1.m' / Lvl2 / Lvl3 (位于/materials)
# 此处标注：需实现 materials/materials_parameters_lvlx.py 脚本，功能：
# 根据路面设计等级读取材料参数（AC层深度、热参数、粒料SWCC参数等）
print("Initializing materials properties...")
# from materials import materials_parameters_lvl1, materials_parameters_lvl2, materials_parameters_lvl3
if pave_level_input == 1:
    # gran_ID, gran_MR, gran_humidity, gran_SWCC_parameters, AC_pave_depth, AC_placement_temp, asph_absorvipity, asph_emissivity, asph_thermal_conductivity, pave_layers_number, AC_layers_number = materials_parameters_lvl1.get_parameters()
    pass
elif pave_level_input == 2:
    # import materials_parameters_lvl2; materials_parameters_lvl2.get_parameters()
    pass
elif pave_level_input == 3:
    # import materials_parameters_lvl3; materials_parameters_lvl3.get_parameters()
    pass
else:
    raise ValueError("Illegal level of input for pavement materials. Stopping Execution!")

# 临时赋值（需替换为实际读取值）
gran_ID = np.array([1,2,3])  # 粒料层ID
gran_MR = np.array([200, 300, 150])  # 粒料饱和模量
gran_humidity = np.array([[10, 80], [12, 85], [15, 90]])  # 最优湿度(%)/饱和度(%)
gran_SWCC_parameters = np.array([[0.1, 0.2, 0.3], [0.15, 0.25, 0.35], [0.2, 0.3, 0.4]])  # SWCC参数
AC_pave_depth = 0.15  # AC层总深度（m）
AC_placement_temp = 150  # AC摊铺温度（℃）
asph_absorvipity = 0.9  # 沥青吸收率
asph_emissivity = 0.95  # 沥青发射率
asph_thermal_conductivity = 1.5  # 沥青热导率 (W/m·K)
pave_layers_number = 4  # 总路面层数
AC_layers_number = 1    # AC层数量

# 打印初始化完成信息
print("Program ready to run")
print("Simulation timestep = 12h")
print(f"Project's design life is {design_life} years")

# ===================== 4. 气候数据处理 =====================
# 生成时间戳：设计寿命内的小时级时间序列
start_timestamp = datetime.datetime(2020, 1, 1, 0, 0)
end_timestamp = start_timestamp + datetime.timedelta(days=365*design_life)
long_timestamp = pd.date_range(start=start_timestamp, end=end_timestamp, freq='H')  # 小时级时间戳
short_timestamp = long_timestamp[::12]  # 12小时级时间戳（6AM/6PM）
termination = len(short_timestamp)  # 仿真总步数

# ---------------------- 调用外部脚本：气候数据加载/模拟 ----------------------
# 原MATLAB: climateLoadLocalOCT/XLS / climateSimulator (位于/climate)
# 此处标注：需实现 climate/climate_loader.py 和 climate/climate_simulator.py 脚本，功能：
# climate_level1=True: 加载本地气候数据；False: 调用INIA数据库模拟
climate_random_seed = 42
climate_lvl2_force_recalc = False
print("Simulation will use local climate input [level 1]" if (climate_level1 and run_verbose) else "")
# from climate import climate_loader, climate_simulator
if climate_level1:
    # climate_data = climate_loader.load_local_climate(data_import, run_verbose)  # (timestamp, temp, hum, wspd, rain, srad)
    pass
else:
    # climate_data = climate_simulator.simulate_climate(loc_x, loc_y, run_verbose, climate_lvl2_force_recalc)
    pass

# 临时生成气候数据（示例）
np.random.seed(climate_random_seed)
climate_data = np.column_stack([
    np.arange(len(long_timestamp)),  # 时间戳索引
    np.random.uniform(10, 30, len(long_timestamp)),  # 气温(℃)
    np.random.uniform(40, 90, len(long_timestamp)),  # 湿度(%)
    np.random.uniform(0, 10, len(long_timestamp)),   # 风速(m/s)
    np.random.exponential(0.5, len(long_timestamp)), # 降雨量(mm)
    np.random.uniform(0, 800, len(long_timestamp))  # 太阳辐射(W/m²)
])

# ---------------------- 调用外部脚本：气候数据打乱 ----------------------
# 原MATLAB: climateScrambler (位于/climate)
# 此处标注：需实现 climate/climate_scrambler.py 脚本，功能：混合气候数据增加随机性
# from climate import climate_scrambler
# climate_data = climate_scrambler.scramble_climate(climate_data, climate_random_seed, design_life, start_timestamp, run_verbose)

# 提取气候变量
long_timestamp_idx = climate_data[:, 0]
air_temp = climate_data[:, 1]
humidity = climate_data[:, 2]
wind_spd = climate_data[:, 3]
rain_fall = climate_data[:, 4]
sun_rad = climate_data[:, 5]

# ===================== 5. 材料性能预处理 =====================
# ---------------------- 调用外部脚本：AC层温度计算 ----------------------
# 原MATLAB: HMALayersTemperature (位于/materials)
# 此处标注：需实现 materials/hma_layers_temperature.py 脚本，功能：计算AC层小时级温度
print("Climate/Materials data processing: Calculating temperature in HMA Layers" if run_verbose else "")
# from materials import hma_layers_temperature
# asph_lyr_temp = hma_layers_temperature.calculate_hma_temp(long_timestamp_idx, air_temp, humidity, wind_spd, sun_rad, AC_placement_temp, AC_pave_depth, asph_absorvipity, asph_emissivity, asph_thermal_conductivity, run_verbose)

# ---------------------- 调用外部脚本：时间序列降采样 ----------------------
# 原MATLAB: avgDown (位于根目录)
# 此处标注：需实现 avg_down.py 脚本，功能：将小时级数据平均为12小时级
# import avg_down
# short_asph_lyr_temp = avg_down.average_down(asph_lyr_temp, long_timestamp_idx, short_timestamp)

# 临时赋值
asph_lyr_temp = np.random.uniform(10, 50, (len(long_timestamp), AC_layers_number))
short_asph_lyr_temp = np.array([np.mean(asph_lyr_temp[i:i+12], axis=0) for i in range(0, len(asph_lyr_temp), 12)])

# ---------------------- 调用外部脚本：粒料SWCC和非饱和导水率 ----------------------
# 原MATLAB: kUnsatSWCC (位于/materials)
# 此处标注：需实现 materials/k_unsat_swcc.py 脚本，功能：计算粒料非饱和导水率
print("Climate/Materials data processing: Calculating SWCC and k_unSat for granular materials" if run_verbose else "")
# from materials import k_unsat_swcc
# granular_KSWCC = k_unsat_swcc.calculate_k_unsat(gran_SWCC_parameters, run_verbose)

# ===================== 6. 交通数据预处理 =====================
# ---------------------- 调用外部脚本：交通仿真 ----------------------
# 原MATLAB: trafficSimulator (位于/trafficProcessing)
# 此处标注：需实现 traffic_processing/traffic_simulator.py 脚本，功能：生成12小时级交通数据
# from traffic_processing import traffic_simulator
# design_traffic, design_AADT = traffic_simulator.simulate_traffic(short_timestamp, AADT_base_year, AADT_growth_rate, AADT_monthly_distr, AADT_daily_distr, AADT_hourly_distr)

# ---------------------- 调用外部脚本：交通转轴载 ----------------------
# 原MATLAB: trafficToAxes (位于/trafficProcessing)
# 此处标注：需实现 traffic_processing/traffic_to_axes.py 脚本，功能：将交通量转为各类型轴次
# from traffic_processing import traffic_to_axes
# axles_single_light, axles_single6, axles_single105, axles_tandem18, axles_tandem10, axles_tandem14, axles_tridem = traffic_to_axes.convert_traffic_to_axes(design_traffic, traffic_load_perc, traffic_axle_load)

# 临时赋值
axles_single_light = np.zeros(termination)
axles_single6 = np.zeros(termination)
axles_single105 = np.zeros(termination)
axles_tandem18 = np.zeros(termination)
axles_tandem10 = np.zeros(termination)
axles_tandem14 = np.zeros(termination)
axles_tridem = np.zeros(termination)

# ===================== 7. 仿真变量初始化 =====================
# 气候/水力变量
surface_runoff = np.zeros((termination, 1))          # 地表径流
surface_infiltration = np.zeros((termination, 1))    # 地表入渗
layers_moisture = np.zeros((termination, pave_layers_number - AC_layers_number + 1))  # 各层湿度(%)
lateral_runoff = np.copy(layers_moisture)            # 侧向径流(m³/m²)

# --- 修复点1：补充土基层的最优湿度数据，使维度匹配 ---
# 原gran_humidity只有3行（3个粒料层），新增第4行（土基层）的最优湿度(18%)和饱和度(95%)
gran_humidity = np.array([[10, 80], [12, 85], [15, 90], [18, 95]])
layers_moisture[0, :] = gran_humidity[:, 0].T        # 初始化湿度
# --- 修复结束 ---

short_rainfall = np.zeros((termination, 1))          # 12小时级降雨量

# 材料模量变量
MR = np.zeros((termination, 1 + pave_layers_number - AC_layers_number))  # 粒料+土基模量

# 损坏指标变量
rut_depth = np.zeros((termination, 1 + len([0.1, 0.2, 0.3, 0.4])))  # 车辙深度(m)
alligator_crack = np.zeros((termination, AC_layers_number))          # 鳄鱼开裂(%)
top_down_crack = np.zeros((termination, 1))                          # 自上而下开裂(m/km)
IRI = np.zeros((termination, 1))                                     # 国际平整度指数(m/km)
PSI = np.zeros((termination, 1))                                     # 路面服务性能指数(无量纲)       # 12小时级降雨量

# 材料模量变量
MR = np.zeros((termination, 1 + pave_layers_number - AC_layers_number))  # 粒料+土基模量

# 损坏指标变量
rut_depth = np.zeros((termination, 1 + len([0.1, 0.2, 0.3, 0.4])))  # 车辙深度(m)
alligator_crack = np.zeros((termination, AC_layers_number))          # 鳄鱼开裂(%)
top_down_crack = np.zeros((termination, 1))                          # 自上而下开裂(m/km)
IRI = np.zeros((termination, 1))                                     # 国际平整度指数(m/km)
PSI = np.zeros((termination, 1))                                     # 路面服务性能指数(无量纲)

# ===================== 8. 核心仿真循环 =====================
print("Starting pavement performance simulation...")
for k in range(termination):
    # 当前时间
    current_time = short_timestamp[k]
    current_year = current_time.year
    current_month = current_time.month
    current_day = current_time.day
    current_hour = current_time.hour
    
    # 进度打印
    if run_verbose:
        progress = (k+1) * 100 / termination
        print(f"Analyzing pavement condition on date {current_year}-{current_month}-{current_day} at {current_hour}:00 -- {progress:.1f}% completed.")
    
    # ---------------------- 调用外部脚本：气候模块 ----------------------
    # 原MATLAB: run 'climateModule.m' (位于/climate)
    # 此处标注：需实现 climate/climate_module.py 脚本，功能：计算当前时间步的径流、入渗、层湿度
    # from climate import climate_module
    # surface_runoff[k], surface_infiltration[k], layers_moisture[k], lateral_runoff[k], short_rainfall[k] = climate_module.run_climate_module(k, short_timestamp, rain_fall, layers_moisture, run_verbose)
    
    # ---------------------- 调用外部脚本：材料模量计算 ----------------------
    # 原MATLAB: calculateMR (位于/materials)
    # 此处标注：需实现 materials/calculate_mr.py 脚本，功能：基于湿度计算实时模量
    # from materials import calculate_mr
    # MR[k, :] = calculate_mr.calculate_mr(gran_ID, layers_moisture[k, :].T, gran_MR, gran_humidity[:, 1], gran_humidity[:, 0])
    
    # ---------------------- 调用外部脚本：线弹性力学分析 ----------------------
    # 原MATLAB: run 'MLEFrontEnd.m' (位于/elasticLinearAnalysis)
    # 此处标注：需实现 elastic_linear_analysis/mle_front_end.py 脚本，功能：计算轴载下的应力应变
    # from elastic_linear_analysis import mle_front_end
    # stresses, strains = mle_front_end.calculate_stress_strain(k, MR[k], axles_single_light, axles_single6, axles_single105, axles_tandem18, axles_tandem10, axles_tandem14, axles_tridem, run_verbose)
    
    # ---------------------- 调用外部脚本：损坏计算 ----------------------
    if run_verbose:
        print(f"\t Computing distress increase on date {current_year}-{current_month}-{current_day} at {current_hour}:00")
    
    # 车辙计算
    # 原MATLAB: run 'rutDepthCalcFrontEnd.m'
    # 标注：需实现 distress_calculation/rut_depth_calc_front_end.py
    # from distress_calculation import rut_depth_calc_front_end
    # rut_depth[k, :] = rut_depth_calc_front_end.calculate_rut_depth(k, stresses, strains, rut_depth[k-1], run_verbose)
    rut_depth[k, :] = np.real(rut_depth[k, :])  # 确保实数
    
    # 鳄鱼开裂计算
    # 原MATLAB: run 'alligatorCalcFrontEnd.m'
    # 标注：需实现 distress_calculation/alligator_calc_front_end.py
    # from distress_calculation import alligator_calc_front_end
    # alligator_crack[k, :] = alligator_calc_front_end.calculate_alligator_crack(k, stresses, strains, alligator_crack[k-1], run_verbose)
    
    # IRI/PSI计算
    # 原MATLAB: run 'IRIPSICalcFrontEnd.m'
    # 标注：需实现 distress_calculation/iri_psi_calc_front_end.py
    # from distress_calculation import iri_psi_calc_front_end
    # IRI[k], PSI[k] = iri_psi_calc_front_end.calculate_iri_psi(k, rut_depth[k], alligator_crack[k], top_down_crack[k], run_verbose)

# ===================== 9. 结果可视化 =====================
# ---------------------- 调用外部脚本：绘图工具 ----------------------
# 原MATLAB: plotClimateVariables/plotTrafficData等 (位于/plottingTools)
# 此处标注：需实现 plotting_tools/plot_xxx.py 系列脚本
plotted15 = plotted21 = plotted31 = plotted3233 = plotted34 = plotted4142 = plotted4344 = plotted45 = 1
if create_figures[0] > 0:
    # from plotting_tools import plot_climate_variables
    # plotted15 = plot_climate_variables.plot_climate(long_timestamp, air_temp, humidity, wind_spd, sun_rad, rain_fall)
    pass

if create_figures[1] > 0:
    # from plotting_tools import plot_traffic_data
    # plotted21, simple_traffic_report = plot_traffic_data.plot_traffic(short_timestamp, design_AADT[1:])
    pass

if create_figures[2] > 0:
    # from plotting_tools import plot_hma_temperature, plot_soil_hydraulics, plot_mr
    # plotted31 = plot_hma_temperature.plot_hma_temp(long_timestamp, air_temp, asph_lyr_temp)
    # plotted3233 = plot_soil_hydraulics.plot_soil_hydraulics(short_timestamp, short_rainfall, layers_moisture, surface_infiltration, surface_runoff)
    # plotted34 = plot_mr.plot_mr(short_timestamp, MR)
    pass

if create_figures[3] > 0:
    # from plotting_tools import plot_rut_depth, plot_alligator, plot_iri_psi
    # plotted4142 = plot_rut_depth.plot_rut_depth(short_timestamp, rut_depth)
    # plotted4344 = plot_alligator.plot_alligator(short_timestamp, alligator_crack)
    # plotted45 = plot_iri_psi.plot_iri_psi(short_timestamp, IRI, PSI)
    pass

# 绘图检查
plot_check = plotted15 * plotted31 * plotted3233 * plotted34 * plotted4142 * plotted4344 * plotted45
if run_verbose:
    if plot_check == 0:
        print("Uh-oh:: at least one of the plots did not generate")
        faily_plot = [plotted15, plotted31, plotted3233, plotted34, plotted4142, plotted4344, plotted45]
        aux_plot_list = ["figure 1-5", "Figure 31", "Figure 32-33", "Figure 34", "Figure 4142", "Figure4344", "Figure45"]
        failed_plots = [aux_plot_list[i] for i in range(len(faily_plot)) if faily_plot[i] == 0]
        print(f"The plots in {', '.join(failed_plots)} did not generate properly")
    else:
        print("All plots generated OK")

# ===================== 10. 数据导出 =====================
# 复制Excel模板
final_name_xlsx = f"{save_data_name}.xlsx"
template_path = "./dataImporting/dataExportTemplate.xlsx"
if os.path.exists(template_path):
    shutil.copy(template_path, final_name_xlsx)
else:
    print(f"Warning: Template file {template_path} not found, creating new Excel file.")
    pd.DataFrame().to_excel(final_name_xlsx)

# ---------------------- 调用外部脚本：数据导出 ----------------------
# 原MATLAB: run dataExportOCT.m / dataExportXLS.m
# 此处标注：需实现 data_export.py 脚本，功能：将仿真结果写入Excel
# import data_export
# data_export.export_to_excel(final_name_xlsx, short_timestamp, rut_depth, alligator_crack, IRI, PSI, MR, layers_moisture, run_verbose)

# 工作区清理
do_the_cleanup = input("Perform Workspace cleanup (remove unnecessary variables)? - 1 means 'Yes': ")
if do_the_cleanup.strip() == "1":
    # 原MATLAB: run workspaceCleanup.m
    # 标注：需实现 workspace_cleanup.py 脚本
    # import workspace_cleanup
    # workspace_cleanup.cleanup()
    pass

# 保存MAT格式数据（Python用npz格式替代）
print("Pavement Simulation completed!")
final_name_npz = f"{save_data_name}.npz"
print(f"Saving numerical outputs to {final_name_npz}")
np.savez(
    final_name_npz,
    short_timestamp=short_timestamp,
    rut_depth=rut_depth,
    alligator_crack=alligator_crack,
    IRI=IRI,
    PSI=PSI,
    MR=MR,
    layers_moisture=layers_moisture
)

print("----------All completed!-----------")
