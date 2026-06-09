from omegaconf import DictConfig
from .abide import load_abide_data
from .dataloader import init_dataloader, init_stratified_dataloader
from typing import List
import torch.utils as utils


def dataset_factory(cfg: DictConfig) -> List[utils.data.DataLoader]:

    assert cfg.dataset.name in ['abide']

    final_timeseires, final_pearson, labels, site = eval(
        f"load_{cfg.dataset.name}_data")(cfg)

    if cfg.dataset.stratified:
        if cfg.dataset.get("stratify_by_site", False):
            stratified = (labels * cfg.dataset.num_sites + site).cpu().numpy()
        else:
            stratified = labels.cpu().numpy()
        return init_stratified_dataloader(
            cfg, final_timeseires, final_pearson, labels, stratified, site
        )

    return init_dataloader(cfg, final_timeseires, final_pearson, labels, site)