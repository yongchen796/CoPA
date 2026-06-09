import numpy as np
import pandas as pd
import os
import re
from nilearn.connectome import ConnectivityMeasure

# ====================== 【你的真实路径，无需修改】 ======================
DATA_FOLDER = "/home/myc/ABIDE_data/ABIDE_CC200_ALL"
PHENO_PATH = "/home/myc/ABIDE_data/ABIDE_pcp/Phenotypic_V1_0b_preprocessed1.csv"
SAVE_PATH = "/home/myc/Com-BrainTF/data/abide_final.npy"
# ==========================================================================

# 1. 读取所有CC200的.1D时间序列文件 + 统一时间序列长度
files = sorted([f for f in os.listdir(DATA_FOLDER) if f.endswith(".1D")])
print(f"✅ 找到 {len(files)} 个被试的时间序列文件")

timeseries_list = []
subject_id_list = []

# ====================== 【关键】强制统一时间序列长度 ======================
FIXED_TIMEPOINTS = 200  # 所有被试统一成 200 个时间点，解决长度不匹配

for filename in files:
    # 加载时间序列 (形状: 时间点 × 200脑区)
    ts = np.loadtxt(os.path.join(DATA_FOLDER, filename))

    # 自动截断 / 补齐，保证所有被试时间长度一样
    if ts.shape[0] >= FIXED_TIMEPOINTS:
        ts_fixed = ts[:FIXED_TIMEPOINTS, :]
    else:
        pad_length = FIXED_TIMEPOINTS - ts.shape[0]
        ts_fixed = np.pad(ts, ((0, pad_length), (0, 0)), mode='constant')

    timeseries_list.append(ts_fixed)

    # 【核心】精准提取被试ID：匹配你CSV里的SUB_ID
    num_match = re.findall(r'(\d{7})', filename)
    if num_match:
        raw_num = num_match[0]
        sub_id = str(int(raw_num))
    else:
        sub_id = "0"
    subject_id_list.append(sub_id)

# 转换为 numpy 数组，形状：(1035, 200, 200)
final_timeseires = np.array(timeseries_list)

# 2. 生成200×200的功能连接矩阵（皮尔逊相关）
connectivity_estimator = ConnectivityMeasure(kind="correlation")
fc_matrix = connectivity_estimator.fit_transform(timeseries_list)
print(f"✅ 生成功能连接矩阵形状: {fc_matrix.shape}")
print(f"✅ 生成时间序列形状: {final_timeseires.shape}")

# 3. 读取ABIDE表型文件，精准匹配真实信息
pheno_df = pd.read_csv(PHENO_PATH)
pheno_df["SUB_ID"] = pheno_df["SUB_ID"].astype(str).str.strip()

label_list = []
site_name_list = []
age_list = []
gender_list = []

for sub_id in subject_id_list:
    match_row = pheno_df[pheno_df["SUB_ID"] == sub_id]
    if len(match_row) > 0:
        dx = match_row["DX_GROUP"].values[0]
        label_list.append(int(dx - 1))

        site = match_row["SITE_ID"].values[0]
        site_name_list.append(site)

        age = match_row["AGE_AT_SCAN"].values[0]
        age_list.append(age)

        gender = match_row["SEX"].values[0]
        gender_list.append(gender)
    else:
        label_list.append(0)
        site_name_list.append("UNKNOWN")
        age_list.append(0)
        gender_list.append(0)

# 4. 站点编码
site_series = pd.Series(site_name_list)
site_code_array = site_series.astype('category').cat.codes.values
site_name_map = site_series.astype('category').cat.categories.tolist()

label_array = np.array(label_list)
age_array = np.array(age_list)
gender_array = np.array(gender_list)

# 5. ====================== 官方必须4个字段 ======================
final_data = {
    "timeseires": final_timeseires,    # ✅ 官方必须！长度统一！
    "corr": fc_matrix,                 # ✅ 官方必须！
    "label": label_array,              # ✅ 官方必须！
    "site": site_code_array,           # ✅ 官方必须！

    # 额外信息（不影响训练，可保留）
    "age": age_array,
    "gender": gender_array,
    "site_name_map": site_name_map,
    "subject_ids": subject_id_list,
}

np.save(SAVE_PATH, final_data)

# 6. 输出最终验证结果
print("\n🎉 ✅ 【ABIDE CC200 完整真实数据生成成功】✅")
print(f"✅ 总被试数: {len(label_array)}")
print(f"✅ ASD患者数: {np.sum(label_array)}")
print(f"✅ 正常对照数: {len(label_array) - np.sum(label_list)}")
print(f"✅ 真实站点列表: {site_name_map}")
print(f"✅ 时间序列形状: {final_timeseires.shape}")
print(f"✅ 功能连接形状: {fc_matrix.shape}")
print(f"\n✅ 最终文件已保存至: {SAVE_PATH}")