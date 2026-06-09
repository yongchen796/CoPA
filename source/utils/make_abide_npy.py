import os
import numpy as np
from tqdm import tqdm

# ====================== 服务器路径（已经帮你填好！） ======================
DATA_DIR = "/home/myc/ABIDE_data/ABIDE_CC200_ALL"
SAVE_PATH = "/home/myc/Com-BrainTF/data/abide.npy"
# ======================================================================

all_fc = []

print("正在读取所有 .1D 文件并生成 FC 矩阵...")

for fname in tqdm(os.listdir(DATA_DIR)):
    if not fname.lower().endswith(".1d"):
        continue

    # 1. 读取时间序列
    path = os.path.join(DATA_DIR, fname)
    ts = np.loadtxt(path)

    # 2. 标准化（必须！）
    ts = (ts - ts.mean(axis=0)) / (ts.std(axis=0) + 1e-6)

    # 3. 计算功能连接 FC
    fc = np.corrcoef(ts.T)
    fc = np.nan_to_num(fc)
    fc = np.arctanh(fc)     # Fisher Z 变换（论文标准）

    all_fc.append(fc)

# 合成最终 abide.npy
all_fc = np.array(all_fc)

# 保存
np.save(SAVE_PATH, all_fc)

print("\n🎉 ✅ 全部完成！")
print(f"📦 生成的 abide.npy shape = {all_fc.shape}")
print(f"📍 保存路径：{SAVE_PATH}")
