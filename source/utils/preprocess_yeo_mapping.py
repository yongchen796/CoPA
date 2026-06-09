import nibabel as nib
import numpy as np
import pickle
import collections
from nilearn.image import resample_to_img

# ======================
# 路径（你的官方文件）
# ======================
aal_path = "/home/myc/nilearn_data/aal_SPM12/5d72fe1c9daf02b658cbf1f7e7026e0f/AAL.nii"
yeo_path = "/home/myc/nilearn_data/yeo_2011/Yeo_JNeurophysiol11_MNI152/Yeo2011_7Networks_MNI152_FreeSurferConformed1mm_LiberalMask.nii.gz"

# ======================
# 加载 + 对齐
# ======================
aal_img = nib.load(aal_path)
yeo_img = nib.load(yeo_path)

yeo_img = resample_to_img(
    yeo_img, aal_img,
    interpolation='nearest',
    force_resample=True,
    copy_header=True
)

aal_data = aal_img.get_fdata().astype(int)
yeo_data = yeo_img.get_fdata().astype(int)
if yeo_data.ndim == 4:
    yeo_data = yeo_data[..., 0]

# ======================
# AAL 真实标签
# ======================
aal_roi_labels = np.unique(aal_data)
aal_roi_labels = aal_roi_labels[aal_roi_labels > 0]

aal2yeo = {}

# ======================
# ✅ 标准论文做法：保留 -1 作为 non-cortical
# ======================
for idx, roi_id in enumerate(aal_roi_labels):
    mask = (aal_data == roi_id)
    yeo_voxels = yeo_data[mask]
    yeo_voxels = yeo_voxels[yeo_voxels > 0]

    if len(yeo_voxels) == 0:
        aal2yeo[idx] = -1   # 👈 保留！
        continue

    labels, counts = np.unique(yeo_voxels, return_counts=True)
    dominant = labels[np.argmax(counts)]
    aal2yeo[idx] = int(dominant)

# ======================
# 保存
# ======================
with open("node_clus_map.pickle", "wb") as f:
    pickle.dump(aal2yeo, f)

# ======================
# 输出标准分布
# ======================
print("✅ MICCAI/Com-BrainTF 标准映射完成！")
print("分布（含非皮层 -1）:", collections.Counter(aal2yeo.values()))
print("Yeo unique:", np.unique(yeo_data))
print("AAL affine:\n", aal_img.affine)
print("Yeo affine:\n", yeo_img.affine)
print("AAL ROI voxel count sample:", np.sum(aal_data == 1))
print("Yeo overlap sample:", yeo_data[aal_data == 1])
print(np.unique(aal_data))
print("Mapping size:", len(aal2yeo))