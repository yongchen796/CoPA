import argparse

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from source.models.COMTF.comtf import ComBrainTF


def build_config():
    return OmegaConf.create(
        {
            "dataset": {"node_sz": 200, "num_sites": 17},
            "model": {
                "sizes": [360, 16],
                "pooling": [False, True],
                "pos_encoding": "none",
                "orthogonal": True,
                "freeze_center": False,
                "project_assignment": True,
                "assignment_similarity": "dot",
                "assignment_temperature": 1.0,
                "use_dec_encoder": True,
                "pool_original_features": False,
                "community_constrained_prototypes": True,
                "prototypes_per_community": 2,
                "pos_embed_dim": 360,
                "nhead": 8,
                "num_MHSA": 1,
                "dropout": 0.0,
                "transformer_hidden_size": 1024,
                "token_mlp_hidden_size": 512,
            },
        }
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument(
        "--data", default="/home/myc/Com-BrainTF/data/abide_final.npy"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ComBrainTF(build_config()).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    data = np.load(args.data, allow_pickle=True).item()
    time_series = torch.from_numpy(data["timeseires"]).float()
    node_features = torch.from_numpy(data["corr"]).float()

    assignments = []
    prototype_features = []
    with torch.no_grad():
        for start in range(0, len(node_features), args.batch_size):
            end = start + args.batch_size
            model(
                time_series[start:end].to(device),
                node_features[start:end].to(device),
            )
            features = model.get_hierarchical_features()
            assignments.append(features["assignment"].cpu())
            prototype_features.append(features["prototype_features"].cpu())

    assignment = torch.cat(assignments)
    pooled = torch.cat(prototype_features)
    print(f"subjects={len(assignment)}")

    for community in range(8):
        start = community * 2
        pair_assignment = assignment[:, :, start:start + 2]
        active = pair_assignment.sum(dim=-1) > 0
        pair_assignment = pair_assignment[active]
        mean_usage = pair_assignment.mean(dim=0)
        entropy = -(
            pair_assignment.clamp_min(1e-8)
            * pair_assignment.clamp_min(1e-8).log()
        ).sum(dim=-1).mean()
        normalized_entropy = entropy / np.log(2.0)
        pair_cosine = F.cosine_similarity(
            pooled[:, start], pooled[:, start + 1], dim=-1
        ).mean()
        pair_distance = (
            pooled[:, start] - pooled[:, start + 1]
        ).norm(dim=-1).mean()
        print(
            f"community={community} usage={mean_usage.tolist()} "
            f"entropy={normalized_entropy.item():.4f} "
            f"pooled_cosine={pair_cosine.item():.4f} "
            f"pooled_distance={pair_distance.item():.4f}"
        )


if __name__ == "__main__":
    main()
