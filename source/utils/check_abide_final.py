import numpy as np

# 加载最终数据
data = np.load("/home/myc/Com-BrainTF/data/abide_final.npy", allow_pickle=True).item()

# 取出关键信息
label = data["label"]
site = data["site"]
subids = data["subject_ids"]
site_map = data["site_name_map"]

print("="*80)
print("📊 查看前 100 个被试：SUB_ID | 站点编号 | 站点名称 | 标签(0=TDC,1=ASD)")
print("="*80)

# 打印前100个
for i in range(100):
    sid = subids[i]
    s = site[i]
    s_name = site_map[s]
    l = label[i]
    print(f"第{i+1:3d} | SUB_ID:{sid:6s} | 站点:{s:2d} ({s_name:10s}) | 标签:{l}")

# 整体统计
print("\n" + "="*80)
print("📊 整体统计（1035人全真实）")
print("="*80)
print(f"总人数：{len(label)}")
print(f"ASD 患者：{np.sum(label)}")
print(f"TDC 正常：{len(label)-np.sum(label)}")
print(f"真实站点：{site_map}")