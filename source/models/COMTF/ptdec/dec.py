"""
From https://github.com/vlukiyanov/pt-dec
"""

import torch
import torch.nn as nn
from typing import Tuple
from .cluster import ClusterAssignment


class DEC(nn.Module):
    def __init__(
        self,
        cluster_number: int,
        hidden_dimension: int,
        encoder: torch.nn.Module,
        alpha: float = 1.0,
        orthogonal=True,
        freeze_center=True,
        project_assignment=True,
        assignment_similarity=None,
        assignment_temperature=1.0,
        use_encoder=True,
        pool_original_features=False,
    ):
        """
        Module which holds all the moving parts of the DEC algorithm, as described in
        Xie/Girshick/Farhadi; this includes the AutoEncoder stage and the ClusterAssignment stage.

        :param cluster_number: number of clusters
        :param hidden_dimension: hidden dimension, output of the encoder
        :param encoder: encoder to use
        :param alpha: parameter representing the degrees of freedom in the t-distribution, default 1.0
        """
        super(DEC, self).__init__()
        self.encoder = encoder
        self.hidden_dimension = hidden_dimension
        self.cluster_number = cluster_number
        self.alpha = alpha
        self.use_encoder = use_encoder
        self.pool_original_features = pool_original_features
        self.assignment = ClusterAssignment(
            cluster_number,
            self.hidden_dimension,
            alpha,
            orthogonal=orthogonal,
            freeze_center=freeze_center,
            project_assignment=project_assignment,
            assignment_similarity=assignment_similarity,
            assignment_temperature=assignment_temperature,
        )

        self.loss_fn = nn.KLDivLoss(reduction="sum")

    def set_assignment_mask(self, assignment_mask: torch.Tensor) -> None:
        self.assignment.set_assignment_mask(assignment_mask)

    def forward(self, batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the cluster assignment using the ClusterAssignment after running the batch
        through the encoder part of the associated AutoEncoder module.

        :param batch: [batch size, embedding dimension] FloatTensor
        :return: [batch size, number of clusters] FloatTensor
        """
        node_num = batch.size(1)
        batch_size = batch.size(0)

        if self.use_encoder:
            # [batch size, embedding dimension]
            flattened_batch = batch.view(batch_size, -1)
            encoded = self.encoder(flattened_batch)
            # [batch size * node_num, hidden dimension]
            encoded = encoded.view(batch_size * node_num, -1)
        else:
            encoded = batch.reshape(batch_size * node_num, -1)
        # [batch size * node_num, cluster_number]
        assignment = self.assignment(encoded)
        # [batch size, node_num, cluster_number]
        assignment = assignment.view(batch_size, node_num, -1)
        # [batch size, node_num, hidden dimension]
        encoded = encoded.view(batch_size, node_num, -1)
        # Feature-aware prototype pooling: weighted mean of the ROI embeddings
        # assigned to each prototype.
        # [batch size, cluster_number, hidden dimension]
        pooling_features = batch if self.pool_original_features else encoded
        weighted_sum = torch.bmm(
            assignment.transpose(1, 2), pooling_features
        )
        assignment_mass = assignment.sum(dim=1).unsqueeze(-1)
        node_repr = weighted_sum / assignment_mass.clamp_min(1e-8)
        return node_repr, assignment

    def target_distribution(self, batch: torch.Tensor) -> torch.Tensor:
        """
        Compute the target distribution p_ij, given the batch (q_ij), as in 3.1.3 Equation 3 of
        Xie/Girshick/Farhadi; this is used the KL-divergence loss function.

        :param batch: [batch size, number of clusters] Tensor of dtype float
        :return: [batch size, number of clusters] Tensor of dtype float
        """
        frequency = torch.sum(batch, dim=0).clamp_min(1e-8)
        weight = (batch ** 2) / frequency
        normalizer = torch.sum(weight, dim=1, keepdim=True).clamp_min(1e-8)
        return weight / normalizer

    def loss(self, assignment):
        flattened_assignment = assignment.view(-1, assignment.size(-1)).clamp_min(1e-8)
        flattened_assignment = flattened_assignment / flattened_assignment.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-8)
        target = self.target_distribution(flattened_assignment).detach()
        return self.loss_fn(flattened_assignment.log(), target) / flattened_assignment.size(0)

    def get_cluster_centers(self) -> torch.Tensor:
        """
        Get the cluster centers, as computed by the encoder.

        :return: [number of clusters, hidden dimension] Tensor of dtype float
        """
        return self.assignment.get_cluster_centers()
