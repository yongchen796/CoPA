import numpy as np
import torch
from .preprocess import StandardScaler
from omegaconf import DictConfig, open_dict


def load_abide_data(cfg: DictConfig):

    data = np.load(cfg.dataset.path, allow_pickle=True).item()
    final_timeseires = data["timeseires"]
    final_pearson = data["corr"]
    labels = np.asarray(data["label"], dtype=np.int64)
    site = np.asarray(data["site"], dtype=np.int64)

    if "site_name_map" in data:
        site_aliases = {
            "LEUVEN_1": "LEUVEN",
            "LEUVEN_2": "LEUVEN",
            "UCLA_1": "UCLA",
            "UCLA_2": "UCLA",
            "UM_1": "UM",
            "UM_2": "UM",
        }
        site_names = np.asarray(data["site_name_map"])[site]
        physical_site_names = np.asarray(
            [site_aliases.get(str(name), str(name)) for name in site_names]
        )
        _, site = np.unique(physical_site_names, return_inverse=True)
        site = site.astype(np.int64)

    scaler = StandardScaler(mean=np.mean(
        final_timeseires), std=np.std(final_timeseires))

    final_timeseires = scaler.transform(final_timeseires)

    final_timeseires, final_pearson = [torch.from_numpy(
        data).float() for data in (final_timeseires, final_pearson)]
    labels = torch.from_numpy(labels).long()
    site = torch.from_numpy(site).long()

    with open_dict(cfg):
        cfg.dataset.node_sz, cfg.dataset.node_feature_sz = final_pearson.shape[1:]
        cfg.dataset.timeseries_sz = final_timeseires.shape[2]
        cfg.dataset.num_sites = int(torch.unique(site).numel())

    return final_timeseires, final_pearson, labels, site
