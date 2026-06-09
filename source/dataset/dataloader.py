import torch
import torch.utils.data as utils
from omegaconf import DictConfig, open_dict
from typing import List
from sklearn.model_selection import StratifiedShuffleSplit
import numpy as np


def init_dataloader(cfg: DictConfig,
                    final_timeseires: torch.tensor,
                    final_pearson: torch.tensor,
                    labels: torch.tensor,
                    site: torch.tensor  # 👈 加了 site
                    ) -> List[utils.DataLoader]:
    labels = labels.long()
    site = site.long()
    length = final_timeseires.shape[0]
    train_length = int(length*cfg.dataset.train_set*cfg.datasz.percentage)
    val_length = int(length*cfg.dataset.val_set)
    if cfg.datasz.percentage == 1.0:
        test_length = length-train_length-val_length
    else:
        test_length = int(length*(1-cfg.dataset.val_set-cfg.dataset.train_set))

    with open_dict(cfg):
        cfg.steps_per_epoch = (
            train_length - 1) // cfg.dataset.batch_size + 1
        cfg.total_steps = cfg.steps_per_epoch * cfg.training.epochs

    dataset = utils.TensorDataset(
        final_timeseires[:train_length+val_length+test_length],
        final_pearson[:train_length+val_length+test_length],
        labels[:train_length+val_length+test_length],
        site[:train_length+val_length+test_length]  # 👈 加了 site
    )

    train_dataset, val_dataset, test_dataset = utils.random_split(
        dataset,
        [train_length, val_length, test_length],
        generator=torch.Generator().manual_seed(int(cfg.get("seed", 42)))
    )
    
    train_dataloader = utils.DataLoader(
        train_dataset, batch_size=cfg.dataset.batch_size, shuffle=True, drop_last=cfg.dataset.drop_last)
    val_dataloader = utils.DataLoader(
        val_dataset, batch_size=cfg.dataset.batch_size, shuffle=False, drop_last=False)
    test_dataloader = utils.DataLoader(
        test_dataset, batch_size=cfg.dataset.batch_size, shuffle=False, drop_last=False)

    return [train_dataloader, val_dataloader, test_dataloader]


def init_stratified_dataloader(cfg: DictConfig,
                               final_timeseires: torch.tensor,
                               final_pearson: torch.tensor,
                               labels: torch.tensor,
                               stratified: np.array,
                               site: torch.tensor,  # 👈 加了 site
                               ) -> List[utils.DataLoader]:
    labels = labels.long()
    site = site.long()
    stratified = np.asarray(stratified)
    length = final_timeseires.shape[0]
    train_length = int(length*cfg.dataset.train_set*cfg.datasz.percentage)
    val_length = int(length*cfg.dataset.val_set)
    if cfg.datasz.percentage == 1.0:
        test_length = length-train_length-val_length
    else:
        test_length = int(length*(1-cfg.dataset.val_set-cfg.dataset.train_set))

    with open_dict(cfg):
        cfg.steps_per_epoch = (
            train_length - 1) // cfg.dataset.batch_size + 1
        cfg.total_steps = cfg.steps_per_epoch * cfg.training.epochs

    split = StratifiedShuffleSplit(
        n_splits=1, test_size=val_length+test_length, train_size=train_length, random_state=int(cfg.get("seed", 42)))
    for train_index, test_valid_index in split.split(final_timeseires, stratified):
        # 全部都带上 site
        final_timeseires_train, final_pearson_train, labels_train = final_timeseires[train_index], final_pearson[train_index], labels[train_index]
        site_train = site[train_index]  # 👈 加了
        
        final_timeseires_val_test, final_pearson_val_test, labels_val_test = final_timeseires[test_valid_index], final_pearson[test_valid_index], labels[test_valid_index]
        site_val_test = site[test_valid_index]  # 👈 加了
        
        stratified = stratified[test_valid_index]

    split2 = StratifiedShuffleSplit(
        n_splits=1, test_size=test_length, train_size=val_length, random_state=int(cfg.get("seed", 42)) + 1)
    for valid_index, test_index in split2.split(final_timeseires_val_test, stratified):
        final_timeseires_test, final_pearson_test, labels_test = final_timeseires_val_test[test_index], final_pearson_val_test[test_index], labels_val_test[test_index]
        site_test = site_val_test[test_index]  # 👈 加了
        
        final_timeseires_val, final_pearson_val, labels_val = final_timeseires_val_test[valid_index], final_pearson_val_test[valid_index], labels_val_test[valid_index]
        site_val = site_val_test[valid_index]  # 👈 加了

    train_dataset = utils.TensorDataset(
        final_timeseires_train,
        final_pearson_train,
        labels_train,
        site_train  # 👈 加了
    )
    val_dataset = utils.TensorDataset(
        final_timeseires_val,
        final_pearson_val,
        labels_val,
        site_val  # 👈 加了
    )
    test_dataset = utils.TensorDataset(
        final_timeseires_test,
        final_pearson_test,
        labels_test,
        site_test  # 👈 加了
    )

    train_dataloader = utils.DataLoader(
        train_dataset, batch_size=cfg.dataset.batch_size, shuffle=True, drop_last=cfg.dataset.drop_last)
    val_dataloader = utils.DataLoader(
        val_dataset, batch_size=cfg.dataset.batch_size, shuffle=False, drop_last=False)
    test_dataloader = utils.DataLoader(
        test_dataset, batch_size=cfg.dataset.batch_size, shuffle=False, drop_last=False)

    return [train_dataloader, val_dataloader, test_dataloader]