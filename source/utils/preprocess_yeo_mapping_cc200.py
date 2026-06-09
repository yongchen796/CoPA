import nibabel as nib
import numpy as np
import pickle
import collections
from nilearn.image import resample_to_img

# ======================
# 【官方】CC200 模板路径
# ======================
cc200_path = "/home/myc/nilearn_data/CC200/Schaefer2018_200Parcels_7Networks_order_FSLMNI152_1mm.nii"
yeo_path = "/home/myc/nilearn_data/yeo_2011/Yeo_JNeurophysiol11_MNI152/Yeo2011_7Networks_MNI152_FreeSurferConformed1mm_LiberalMask.nii.gz"

# ======================
# 加载 + 空间对齐
# ======================
cc200_img = nib.load(cc200_path)
yeo_img = nib.load(yeo_path)

yeo_img = resample_to_img(
    yeo_img, cc200_img,
    interpolation='nearest',
    force_resample=True,
    copy_header=True
)

cc200_data = cc200_img.get_fdata().astype(int)
yeo_data = yeo_img.get_fdata().astype(int)

if yeo_data.ndim == 4:
    yeo_data = yeo_data[..., 0]

# ======================
# 提取 CC200 脑区标签
# ======================
cc200_roi_labels = np.unique(cc200_data)
cc200_roi_labels = cc200_roi_labels[cc200_roi_labels > 0]

cc2yeo = {}

# ======================
# 分配Yeo网络 + ✅ 关键：ID -1（变成 0~6）
# ======================
for idx, roi_id in enumerate(cc200_roi_labels):
    mask = (cc200_data == roi_id)
    yeo_voxels = yeo_data[mask]
    yeo_voxels = yeo_voxels[yeo_voxels > 0]

    if len(yeo_voxels) == 0:
        cc2yeo[idx] = 0
        continue

    labels, counts = np.unique(yeo_voxels, return_counts=True)
    dominant = labels[np.argmax(counts)]
    
    # ✅ 这里减 1！！！
    cc2yeo[idx] = int(dominant) - 1

# ======================
# 保存
# ======================
with open("/home/myc/Com-BrainTF/data/node_clus_map.pickle", "wb") as f:
    pickle.dump(cc2yeo, f)

# ======================
# 输出验证
# ======================
print("✅ ✅ ✅ CC200 官方映射完成 ✅ ✅ ✅")
print("Mapping size (必须是200):", len(cc2yeo))
print("社区分布（必须是 0~6）：", collections.Counter(cc2yeo.values()))