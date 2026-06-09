cd Com-BrainTF

conda activate comtf 

python -m source \
datasz=100p \
model=comtf \
dataset=ABIDE \
repeat_time=10 \
preprocess=non_mixup


/home/myc/Com-BrainTF/source/dataset/abide.py
这个文件中修改模版数据路径，/home/myc/Com-BrainTF/data这个文件夹下为C200的数据路径
/home/myc/ABIDE_data/ABIDE_pcp/abide.npy这个为AAL的数据集
/home/myc/Com-BrainTF/node_clus_map.pickle这个是AAL对应的划分模板
在/home/myc/Com-BrainTF/source/models/COMTF/comtf.py中修改划分模板路径


    # def save_attention_weights(self):
    #     attn_weights = []
    #     labels = []
    #     assign_matrices = []
    #     attn_weights_local = []
    #     self.model.eval()
    #     for time_series, node_feature, label in self.train_dataloader:
    #         time_series, node_feature, label = time_series.cuda(), node_feature.cuda(), label.cuda()
    #         prediction, _ = self.model(time_series, node_feature)

    #         assignMat = self.model.get_assign_mat()
    #         assign_np = assignMat.detach().cpu().numpy()
    #         assign_matrices.append(assign_np)

    #         attn = self.model.get_attention_weights()
    #         attn_np = attn[0].detach().cpu().numpy()
    #         label_np = label.detach().cpu().numpy()
    #         labels.append(label_np)
    #         attn_weights.append(attn_np)


    #     for time_series, node_feature, label in self.val_dataloader:
    #         time_series, node_feature, label = time_series.cuda(), node_feature.cuda(), label.cuda()
    #         prediction, _ = self.model(time_series, node_feature)

    #         assignMat = self.model.get_assign_mat()
    #         assign_np = assignMat.detach().cpu().numpy()
    #         assign_matrices.append(assign_np)


    #         attn = self.model.get_attention_weights()
    #         attn_np = attn[0].detach().cpu().numpy()
    #         label_np = label.detach().cpu().numpy()
    #         labels.append(label_np)
    #         attn_weights.append(attn_np)

    #     if self.save_test_attn_weights:
    #         attn_weights_test = []
    #         labels_test = []
    #         assign_matrices_test = []            

    #     for time_series, node_feature, label in self.test_dataloader:
    #         time_series, node_feature, label = time_series.cuda(), node_feature.cuda(), label.cuda()
    #         prediction, _ = self.model(time_series, node_feature)

    #         assignMat = self.model.get_assign_mat()
    #         assign_np = assignMat.detach().cpu().numpy()
    #         assign_matrices.append(assign_np)


    #         attn = self.model.get_attention_weights()
    #         attn_np = attn[0].detach().cpu().numpy()
    #         label_np = label.detach().cpu().numpy()
    #         labels.append(label_np)
    #         attn_weights.append(attn_np)

    #         if self.save_test_attn_weights:
    #             assign_matrices_test.append(assign_np)
    #             labels_test.append(label_np)
    #             attn_weights_test.append(attn_np)


    #     # np.save(self.save_path/f"attnWeights.npy", attn_weights, allow_pickle=True)
    #     np.save(self.save_path/f"labels.npy", labels, allow_pickle=True)
    #     np.save(self.save_path/f"assign_matrices.npy", assign_matrices, allow_pickle=True)

    #     if self.save_test_attn_weights:
    #         np.save(self.save_path/f"attnWeights_test.npy", attn_weights_test, allow_pickle=True)
    #         np.save(self.save_path/f"labels_test.npy", labels_test, allow_pickle=True)
    #         np.save(self.save_path/f"assign_matrices_test.npy", assign_matrices_test, allow_pickle=True)