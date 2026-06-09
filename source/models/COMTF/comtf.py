import torch
import torch.nn as nn
import torch.nn.functional as F
from .ptdec import DEC
from .components import InterpretableTransformerEncoder
from omegaconf import DictConfig
from ..base import BaseModel
import pickle
import numpy as np

class TransPoolingEncoder(nn.Module):
    """
    Transformer encoder with Pooling mechanism.
    Input size: (batch_size, input_node_num, input_feature_size)
    Output size: (batch_size, output_node_num, input_feature_size)
    """

    def __init__(self, input_feature_size, input_node_num, hidden_size, output_node_num, pooling=True, orthogonal=True, freeze_center=False, project_assignment=True, assignment_similarity=None, assignment_temperature=1.0, use_dec_encoder=True, pool_original_features=False, dec_encoder_hidden_size=32, nHead=4, local_transformer=False):
        super().__init__()
        self.transformer = InterpretableTransformerEncoder(d_model=input_feature_size, nhead=nHead,
                                                           dim_feedforward=hidden_size,
                                                           batch_first=True)

        self.local_transformer = local_transformer
        self.node_features = None
        self.pooled_features = None
        if local_transformer:
            self.pooling = False
        else:
            self.pooling = pooling
        if self.pooling:
            if use_dec_encoder:
                encoder_hidden_size = dec_encoder_hidden_size
                self.encoder = nn.Sequential(
                    nn.Linear(
                        input_feature_size * input_node_num,
                        encoder_hidden_size,
                    ),
                    nn.LeakyReLU(),
                    nn.Linear(encoder_hidden_size, encoder_hidden_size),
                    nn.LeakyReLU(),
                    nn.Linear(
                        encoder_hidden_size,
                        input_feature_size * input_node_num,
                    ),
                )
            else:
                self.encoder = nn.Identity()
            self.dec = DEC(
                cluster_number=output_node_num,
                hidden_dimension=input_feature_size,
                encoder=self.encoder,
                orthogonal=orthogonal,
                freeze_center=freeze_center,
                project_assignment=project_assignment,
                assignment_similarity=assignment_similarity,
                assignment_temperature=assignment_temperature,
                use_encoder=use_dec_encoder,
                pool_original_features=pool_original_features,
            )

        if local_transformer:
            self.class_token = nn.ParameterList()
            self.class_token.append(nn.Parameter(torch.Tensor(1,input_feature_size), requires_grad = True).cuda())
            self.class_token.append(nn.Parameter(torch.Tensor(1,input_feature_size), requires_grad = True).cuda())
            self.class_token.append(nn.Parameter(torch.Tensor(1,input_feature_size), requires_grad = True).cuda())
            self.class_token.append(nn.Parameter(torch.Tensor(1,input_feature_size), requires_grad = True).cuda())
            self.class_token.append(nn.Parameter(torch.Tensor(1,input_feature_size), requires_grad = True).cuda())
            self.class_token.append(nn.Parameter(torch.Tensor(1,input_feature_size), requires_grad = True).cuda())
            self.class_token.append(nn.Parameter(torch.Tensor(1,input_feature_size), requires_grad = True).cuda())
            self.class_token.append(nn.Parameter(torch.Tensor(1,input_feature_size), requires_grad = True).cuda())
        self.reset_parameters(local_transformer)

        # Preserve the legacy seed stream without retaining the unused MLP.
        nn.Linear(8 * input_feature_size, 1024)
        nn.Linear(1024, input_feature_size)

    def reset_parameters(self, local_transformer=False):
        if local_transformer:
            for i in range(len(self.class_token)):
                self.class_token[i] = nn.init.xavier_normal_(self.class_token[i])


    def is_pooling_enabled(self):
        return self.pooling

    def forward(self,
            x: torch.tensor, cluster_num=-1):
        bz, node_num, dim = x.shape
        if self.local_transformer:
            class_token = self.class_token[cluster_num]
            class_token = class_token.repeat(bz,1,1)
            x = torch.cat((class_token, x), dim=1)
        x = self.transformer(x)
        if self.local_transformer:
            cls_token = x[:, 0, :]
            x = x[:, 1:, :]
            self.node_features = x
            self.pooled_features = None
            return x, None, cls_token.reshape(x.shape[0], 1, -1)
        else:
            cls_token = x[:, 0, :]
            x = x[:, 1:, :]
            self.node_features = x
            if self.pooling:
                x, assignment = self.dec(x)
                self.pooled_features = x
                return x, assignment, cls_token.reshape(x.shape[0], 1, -1)
            else:
                self.pooled_features = None
                return x, None, cls_token.reshape(x.shape[0], 1, -1)

    def get_attention_weights(self):
        return self.transformer.get_attention_weights()

    def get_node_features(self):
        return self.node_features

    def get_pooled_features(self):
        return self.pooled_features

    def set_assignment_mask(self, assignment_mask):
        if not self.pooling:
            raise RuntimeError("Assignment mask requires an enabled pooling layer")
        self.dec.set_assignment_mask(assignment_mask)

    def loss(self, assignment):
        return self.dec.loss(assignment)


class ComBrainTF(BaseModel):

    def __init__(self, config: DictConfig):

        super().__init__()

        self.attention_list = nn.ModuleList()
        dropout = config.model.get("dropout", 0.0)
        transformer_hidden_size = config.model.get("transformer_hidden_size", 1024)
        token_mlp_hidden_size = config.model.get("token_mlp_hidden_size", 512)
        forward_dim = config.dataset.node_sz

        self.pos_encoding = config.model.pos_encoding
        if self.pos_encoding == 'identity':
            self.node_identity = nn.Parameter(torch.zeros(
                config.dataset.node_sz, config.model.pos_embed_dim), requires_grad=True)
            forward_dim = config.dataset.node_sz + config.model.pos_embed_dim
            nn.init.kaiming_normal_(self.node_identity)

        self.num_MHSA = config.model.num_MHSA
        sizes = config.model.sizes
        sizes[0] = config.dataset.node_sz
        in_sizes = [config.dataset.node_sz] + sizes[:-1]
        do_pooling = config.model.pooling
        self.do_pooling = do_pooling

        self.local_transformer = TransPoolingEncoder(input_feature_size=forward_dim,
                                                     input_node_num=in_sizes[1],
                                                     hidden_size=transformer_hidden_size,
                                                     output_node_num=sizes[1],
                                                     pooling=False,
                                                     orthogonal=config.model.orthogonal,
                                                     freeze_center=config.model.freeze_center,
                                                     project_assignment=config.model.project_assignment,
                                                     assignment_similarity=config.model.get("assignment_similarity"),
                                                     assignment_temperature=config.model.get("assignment_temperature", 1.0),
                                                     use_dec_encoder=config.model.get("use_dec_encoder", True),
                                                     pool_original_features=config.model.get("pool_original_features", False),
                                                     dec_encoder_hidden_size=config.model.get("dec_encoder_hidden_size", 32),
                                                     nHead=config.model.nhead,
                                                     local_transformer=True)

        if config.model.num_MHSA == 1:
                self.attention_list.append(
                    TransPoolingEncoder(input_feature_size=forward_dim,
                                        input_node_num=in_sizes[1],
                                        hidden_size=transformer_hidden_size,
                                        output_node_num=sizes[1],
                                        pooling=do_pooling[1],
                                        orthogonal=config.model.orthogonal,
                                        freeze_center=config.model.freeze_center,
                                        project_assignment=config.model.project_assignment,
                                        assignment_similarity=config.model.get("assignment_similarity"),
                                        assignment_temperature=config.model.get("assignment_temperature", 1.0),
                                        use_dec_encoder=config.model.get("use_dec_encoder", True),
                                        pool_original_features=config.model.get("pool_original_features", False),
                                        dec_encoder_hidden_size=config.model.get("dec_encoder_hidden_size", 32),
                                        nHead=config.model.nhead,
                                        local_transformer=False))
        else:
            for index, size in enumerate(sizes):
                self.attention_list.append(
                    TransPoolingEncoder(input_feature_size=forward_dim,
                                        input_node_num=in_sizes[index],
                                        hidden_size=transformer_hidden_size,
                                        output_node_num=size,
                                        pooling=do_pooling[index],
                                        orthogonal=config.model.orthogonal,
                                        freeze_center=config.model.freeze_center,
                                        project_assignment=config.model.project_assignment,
                                        assignment_similarity=config.model.get("assignment_similarity"),
                                        assignment_temperature=config.model.get("assignment_temperature", 1.0),
                                        use_dec_encoder=config.model.get("use_dec_encoder", True),
                                        pool_original_features=config.model.get("pool_original_features", False),
                                        dec_encoder_hidden_size=config.model.get("dec_encoder_hidden_size", 32),
                                        nHead=config.model.nhead,
                                        local_transformer=False))

        self.dim_reduction = nn.Sequential(
            nn.Linear(forward_dim, 8),
            nn.LeakyReLU(),
            nn.Dropout(dropout)
        )

        self.fc = nn.Sequential(
            nn.Linear(8 * sizes[-1], 256),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 32),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2)
        )

        self.assignMat = None
        self.h_local = None
        self.h_global = None
        self.local_tokens = None
        self.global_token = None
        self.prototype_features = None
        self.mlp = nn.Sequential(
            nn.Linear(8 * forward_dim, token_mlp_hidden_size),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(token_mlp_hidden_size, forward_dim),
            nn.LeakyReLU(),
            nn.Dropout(dropout)
        )

        # Preserve the legacy seed stream without retaining the domain model.
        nn.Linear(forward_dim, 256)
        nn.BatchNorm1d(256)
        nn.Linear(256, 128)
        nn.BatchNorm1d(128)
        nn.Linear(128, config.dataset.get("num_sites", 2))


        file_path = "/home/myc/Com-BrainTF/data/node_clus_map.pickle"
        with open(file_path, 'rb') as handle:
            self.node_clus_map = pickle.load(handle)

        print("✅ Loaded node_clus_map size:", len(self.node_clus_map))
        print("Sample:", list(self.node_clus_map.items())[:50])

        labels = [v for k, v in sorted(self.node_clus_map.items())]
        labels = np.array(labels)

        unique, counts = np.unique(labels, return_counts=True)
        print("🗂️  真实社区编号 : 数量")
        for u, c in zip(unique, counts):
            print(f"社区 {u} : {c} 个脑区")

        # ===================== 【唯一正确】自动计算 8 社区分段 =====================
        labels = [v for k, v in sorted(self.node_clus_map.items())]
        labels = np.array(labels)

        unique_labels = np.unique(labels)
        unique_labels.sort()
        print("✅ 数据中真实存在的社区：", unique_labels)

        # ✅ 就加这三行！！！
        cumulative = np.cumsum(counts)
        self.node_rearranged_len = cumulative.tolist()

        if config.model.get("community_constrained_prototypes", False):
            prototypes_per_community = config.model.get(
                "prototypes_per_community", 2
            )
            community_ids = list(self.node_clus_map.values())
            community_labels = sorted(set(community_ids))
            expected_prototypes = (
                len(community_labels) * prototypes_per_community
            )
            if sizes[-1] != expected_prototypes:
                raise ValueError(
                    f"Expected {expected_prototypes} prototypes for "
                    f"{len(community_labels)} communities x "
                    f"{prototypes_per_community}, got {sizes[-1]}"
                )

            community_to_index = {
                label: index for index, label in enumerate(community_labels)
            }
            assignment_mask = torch.zeros(
                len(community_ids), expected_prototypes, dtype=torch.bool
            )
            for roi_index, community_label in enumerate(community_ids):
                community_index = community_to_index[community_label]
                start = community_index * prototypes_per_community
                assignment_mask[
                    roi_index, start:start + prototypes_per_community
                ] = True

            for encoder in self.attention_list:
                if encoder.is_pooling_enabled():
                    encoder.set_assignment_mask(assignment_mask)

    def rearrange_node_feature(self, node_feature_rearranged, node_feature, rearranged_indices):
        # Rearrange according to node_clus_map which is a dictionary {0:1, 1:3, .... 199:7}
        node_feature_rearranged = node_feature[:, rearranged_indices, :]
        node_feature_rearranged = node_feature_rearranged[:, :, rearranged_indices]
        return node_feature_rearranged

    def forward(self,
                time_seires: torch.tensor,
                node_feature: torch.tensor):

        bz, _, _, = node_feature.shape

        if self.pos_encoding == 'identity':
            pos_emb = self.node_identity.expand(bz, *self.node_identity.shape)
            node_feature = torch.cat([node_feature, pos_emb], dim=-1)

        assignments = []
        attn_weights = []

        node_feature_rearranged = torch.tensor(node_feature.shape).cuda()
        node_feature_rearranged = self.rearrange_node_feature(node_feature_rearranged, node_feature, list(self.node_clus_map.keys()))

        node_feature_rearranged[:,:self.node_rearranged_len[0], :], _, local_class_tokens0  = self.local_transformer(node_feature_rearranged[:, :self.node_rearranged_len[0], :], cluster_num = 0)
        node_feature_rearranged[:,self.node_rearranged_len[0]:self.node_rearranged_len[1], :], _, local_class_tokens1 = self.local_transformer(node_feature_rearranged[:, self.node_rearranged_len[0]:self.node_rearranged_len[1], :], cluster_num = 1)
        node_feature_rearranged[:,self.node_rearranged_len[1]:self.node_rearranged_len[2], :], _, local_class_tokens2 = self.local_transformer(node_feature_rearranged[:, self.node_rearranged_len[1]:self.node_rearranged_len[2], :], cluster_num = 2)
        node_feature_rearranged[:,self.node_rearranged_len[2]:self.node_rearranged_len[3], :], _, local_class_tokens3 = self.local_transformer(node_feature_rearranged[:, self.node_rearranged_len[2]:self.node_rearranged_len[3], :], cluster_num = 3)
        node_feature_rearranged[:,self.node_rearranged_len[3]:self.node_rearranged_len[4], :], _, local_class_tokens4 = self.local_transformer(node_feature_rearranged[:, self.node_rearranged_len[3]:self.node_rearranged_len[4], :], cluster_num = 4)
        node_feature_rearranged[:,self.node_rearranged_len[4]:self.node_rearranged_len[5], :], _, local_class_tokens5 = self.local_transformer(node_feature_rearranged[:, self.node_rearranged_len[4]:self.node_rearranged_len[5], :], cluster_num = 5)
        node_feature_rearranged[:,self.node_rearranged_len[5]:self.node_rearranged_len[6], :], _, local_class_tokens6 = self.local_transformer(node_feature_rearranged[:, self.node_rearranged_len[5]:self.node_rearranged_len[6], :], cluster_num = 6)
        node_feature_rearranged[:,self.node_rearranged_len[6]:self.node_rearranged_len[7], :], _, local_class_tokens7 = self.local_transformer(node_feature_rearranged[:, self.node_rearranged_len[6]:self.node_rearranged_len[7], :], cluster_num = 7)

        self.h_local = node_feature_rearranged
        node_feature = node_feature_rearranged
        class_token = torch.cat((local_class_tokens0,local_class_tokens1,local_class_tokens2,local_class_tokens3,local_class_tokens4,
                                     local_class_tokens5,local_class_tokens6,local_class_tokens7), dim=1)
        self.local_tokens = class_token
        class_token = class_token.reshape((bz, -1))
        class_token = self.mlp(class_token)
        class_token = class_token.reshape((bz, 1, -1))
        node_feature = torch.cat((class_token, node_feature), dim=1)

        if self.num_MHSA == 1:
            node_feature, assign_mat, cls_token = self.attention_list[0](node_feature)
            self.cls_token = cls_token
            assignments.append(assign_mat)
            attn_weights.append(self.attention_list[0].get_attention_weights())
        else:
            for atten in self.attention_list:
                node_feature, _, cls_token = atten(node_feature)
                attn_weights.append(atten.get_attention_weights())

        self.assignMat = assignments[0]
        self.h_global = self.attention_list[-1].get_node_features()
        self.prototype_features = node_feature

        node_feature = self.dim_reduction(node_feature)

        node_feature = node_feature.reshape((bz, -1))

        logits = self.fc(node_feature)

        self.global_token = cls_token.squeeze(1)
        if self.training:
            # The removed discriminator used two dropout masks per batch.
            F.dropout(logits.new_empty((bz, 256)), p=0.3, training=True)
            F.dropout(logits.new_empty((bz, 128)), p=0.3, training=True)
        return logits

    def get_assign_mat(self):
        return self.assignMat

    def get_hierarchical_features(self):
        return {
            "H_local": self.h_local,
            "H_global": self.h_global,
            "local_tokens": self.local_tokens,
            "global_token": self.global_token,
            "prototype_features": self.prototype_features,
            "assignment": self.assignMat,
        }

    def get_attention_weights(self):
        return [atten.get_attention_weights() for atten in self.attention_list]

    def get_local_attention_weights(self):
        return self.local_transformer.get_attention_weights()

    def get_cluster_centers(self) -> torch.Tensor:
        """
        Get the cluster centers, as computed by the encoder.

        :return: [number of clusters, hidden dimension] Tensor of dtype float
        """
        for encoder in self.attention_list:
            if encoder.is_pooling_enabled():
                return encoder.dec.get_cluster_centers()
        raise RuntimeError("No pooling encoder has cluster centers")

    def loss(self, assignments):
        """
        Compute KL loss for the given assignments. Note that not all encoders contain a pooling layer.
        Inputs: assignments: [batch size, number of clusters]
        Output: KL loss
        """
        decs = list(
            filter(lambda x: x.is_pooling_enabled(), self.attention_list))
        assignments = list(filter(lambda x: x is not None, assignments))
        loss_all = None

        for index, assignment in enumerate(assignments):
            if loss_all is None:
                loss_all = decs[index].loss(assignment)
            else:
                loss_all += decs[index].loss(assignment)
        return loss_all