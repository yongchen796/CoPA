"""
From https://github.com/vlukiyanov/pt-dec
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from typing import Optional
from torch.nn.functional import softmax


class ClusterAssignment(nn.Module):
    def __init__(
        self,
        cluster_number: int,
        embedding_dimension: int,
        alpha: float = 1.0,
        cluster_centers: Optional[torch.Tensor] = None,
        orthogonal=True,
        freeze_center=True,
        project_assignment=True,
        assignment_similarity=None,
        assignment_temperature=1.0,
    ) -> None:
        """
        Module to handle the soft assignment, for a description see in 3.1.1. in Xie/Girshick/Farhadi,
        where the Student's t-distribution is used measure similarity between feature vector and each
        cluster centroid.

        :param cluster_number: number of clusters
        :param embedding_dimension: embedding dimension of feature vectors
        :param alpha: parameter representing the degrees of freedom in the t-distribution, default 1.0
        :param cluster_centers: clusters centers to initialise, if None then use Xavier uniform
        """
        super(ClusterAssignment, self).__init__()
        self.embedding_dimension = embedding_dimension
        self.cluster_number = cluster_number
        self.alpha = alpha
        self.project_assignment = project_assignment
        self.assignment_similarity = assignment_similarity
        self.assignment_temperature = assignment_temperature
        self.register_buffer("assignment_mask", None, persistent=False)
        if cluster_centers is None:
            initial_cluster_centers = torch.zeros(
                self.cluster_number, self.embedding_dimension, dtype=torch.float
            )
            nn.init.xavier_uniform_(initial_cluster_centers)

        else:
            initial_cluster_centers = cluster_centers

        if orthogonal:
            orthogonal_cluster_centers = torch.zeros(
                self.cluster_number, self.embedding_dimension, dtype=torch.float
            )
            orthogonal_cluster_centers[0] = initial_cluster_centers[0]
            for i in range(1, cluster_number):
                project = 0
                for j in range(i):
                    project += self.project(
                        initial_cluster_centers[j], initial_cluster_centers[i])
                initial_cluster_centers[i] -= project
                orthogonal_cluster_centers[i] = initial_cluster_centers[i] / \
                    torch.norm(initial_cluster_centers[i], p=2)

            initial_cluster_centers = orthogonal_cluster_centers

        self.cluster_centers = Parameter(
            initial_cluster_centers, requires_grad=(not freeze_center))

    def set_assignment_mask(self, assignment_mask: torch.Tensor) -> None:
        if assignment_mask.ndim != 2:
            raise ValueError("assignment_mask must have shape [node_num, cluster_num]")
        if assignment_mask.shape[1] != self.cluster_number:
            raise ValueError(
                "assignment_mask cluster dimension does not match cluster_number"
            )
        assignment_mask = assignment_mask.to(dtype=torch.bool)
        if not torch.all(assignment_mask.any(dim=1)):
            raise ValueError("Every node must be assigned to at least one prototype")
        self.assignment_mask = assignment_mask

    def _expanded_assignment_mask(self, row_count: int) -> Optional[torch.Tensor]:
        if self.assignment_mask is None:
            return None
        node_count = self.assignment_mask.shape[0]
        if row_count % node_count != 0:
            raise ValueError(
                f"Cannot apply {node_count}-node mask to {row_count} embeddings"
            )
        batch_size = row_count // node_count
        return self.assignment_mask.repeat(batch_size, 1)

    @staticmethod
    def project(u, v):
        return (torch.dot(u, v)/torch.dot(u, u))*u

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """
        Compute the soft assignment for a batch of feature vectors, returning a batch of assignments
        for each cluster.

        :param batch: FloatTensor of [batch size, embedding dimension]
        :return: FloatTensor [batch size, number of clusters]
        """

        if self.assignment_similarity == "cosine":
            normalized_batch = F.normalize(batch, dim=-1)
            normalized_centers = F.normalize(self.cluster_centers, dim=-1)
            soft_assign = normalized_batch @ normalized_centers.T
            soft_assign = soft_assign / max(self.assignment_temperature, 1e-8)
            assignment_mask = self._expanded_assignment_mask(batch.shape[0])
            if assignment_mask is not None:
                soft_assign = soft_assign.masked_fill(
                    ~assignment_mask, torch.finfo(soft_assign.dtype).min
                )
            return softmax(soft_assign, dim=-1)

        if self.assignment_similarity == "dot":
            soft_assign = batch @ self.cluster_centers.T
            soft_assign = soft_assign / max(self.assignment_temperature, 1e-8)
            assignment_mask = self._expanded_assignment_mask(batch.shape[0])
            if assignment_mask is not None:
                soft_assign = soft_assign.masked_fill(
                    ~assignment_mask, torch.finfo(soft_assign.dtype).min
                )
            return softmax(soft_assign, dim=-1)

        if self.project_assignment:

            assignment = batch@self.cluster_centers.T
            # prove
            assignment = torch.pow(assignment, 2)

            norm = torch.norm(self.cluster_centers, p=2, dim=-1).clamp_min(1e-8)
            soft_assign = assignment/norm
            assignment_mask = self._expanded_assignment_mask(batch.shape[0])
            if assignment_mask is not None:
                soft_assign = soft_assign.masked_fill(
                    ~assignment_mask, torch.finfo(soft_assign.dtype).min
                )
            return softmax(soft_assign, dim=-1)

        else:

            norm_squared = torch.sum(
                (batch.unsqueeze(1) - self.cluster_centers) ** 2, 2)
            numerator = 1.0 / (1.0 + (norm_squared / self.alpha))
            power = float(self.alpha + 1) / 2
            numerator = numerator ** power
            assignment_mask = self._expanded_assignment_mask(batch.shape[0])
            if assignment_mask is not None:
                numerator = numerator * assignment_mask
            return numerator / torch.sum(
                numerator, dim=1, keepdim=True
            ).clamp_min(1e-8)

    def get_cluster_centers(self) -> torch.Tensor:
        """
        Get the cluster centers.

        :return: FloatTensor [number of clusters, embedding dimension]
        """
        return self.cluster_centers
