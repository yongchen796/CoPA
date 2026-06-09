from source.utils import accuracy, TotalMeter, count_params, isfloat
import torch
import numpy as np
from pathlib import Path
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.metrics import precision_recall_fscore_support, classification_report
import wandb
from omegaconf import DictConfig
from typing import List
import torch.utils.data as utils
from source.components import LRScheduler
import logging
import pickle

class Train:

    def __init__(self, cfg: DictConfig,
                 model: torch.nn.Module,
                 optimizers: List[torch.optim.Optimizer],
                 lr_schedulers: List[LRScheduler],
                 dataloaders: List[utils.DataLoader],
                 logger: logging.Logger) -> None:

        self.config = cfg
        self.logger = logger
        self.model = model
        self.logger.info(f'#model params: {count_params(self.model)}')
        self.train_dataloader, self.val_dataloader, self.test_dataloader = dataloaders
        self.epochs = cfg.training.epochs
        self.total_steps = cfg.total_steps
        self.optimizers = optimizers
        self.lr_schedulers = lr_schedulers
        self.loss_fn = torch.nn.CrossEntropyLoss(
            label_smoothing=cfg.training.get("label_smoothing", 0.0)
        )
        self.selection_metric = cfg.training.get("selection_metric", "val_accuracy")
        self.selection_smoothing_window = cfg.training.get("selection_smoothing_window", 1)
        self.grad_clip_norm = cfg.training.get("grad_clip_norm", 0.0)
        self.tune_decision_threshold = cfg.training.get("tune_decision_threshold", False)
        self.threshold_metric = cfg.training.get("threshold_metric", "balanced_accuracy")
        self.threshold_min = cfg.training.get("threshold_min", 0.3)
        self.threshold_max = cfg.training.get("threshold_max", 0.7)
        self.threshold_steps = cfg.training.get("threshold_steps", 41)
        self.save_path = Path(cfg.log_path) / cfg.unique_id
        self.save_learnable_graph = cfg.save_learnable_graph
        self.save_attn_weights = cfg.save_attn_weights
        self.save_test_attn_weights = cfg.save_test_attn_weights

        self.init_meters()
        self.mseLoss = torch.nn.MSELoss()
        self.l1Loss = torch.nn.L1Loss()

    def init_meters(self):
        self.train_loss, self.val_loss,\
            self.test_loss, self.train_accuracy,\
            self.val_accuracy, self.test_accuracy = [
                TotalMeter() for _ in range(6)]

    def reset_meters(self):
        for meter in [self.train_accuracy, self.val_accuracy,
                      self.test_accuracy, self.train_loss,
                      self.val_loss, self.test_loss]:
            meter.reset()

    def train_per_epoch(self, optimizer, lr_scheduler):
        self.model.train()

        for time_series, node_feature, label, site in self.train_dataloader:
            label = label.long()
            self.current_step += 1

            lr_scheduler.update(optimizer=optimizer, step=self.current_step)

            time_series = time_series.cuda()
            node_feature = node_feature.cuda()
            label = label.cuda()

            predict = self.model(time_series, node_feature)
            loss = self.loss_fn(predict, label)

            self.train_loss.update_with_weight(loss.item(), label.shape[0])
            optimizer.zero_grad()
            loss.backward()
            if self.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip_norm
                )
            optimizer.step()
            top1 = accuracy(predict, label)[0]
            self.train_accuracy.update_with_weight(top1, label.shape[0])

    def find_decision_threshold(self, labels, probabilities):
        labels = np.asarray(labels, dtype=np.int64)
        probabilities = np.asarray(probabilities)
        thresholds = np.linspace(
            self.threshold_min, self.threshold_max, self.threshold_steps
        )
        best_threshold = 0.5
        best_key = (-float("inf"), -float("inf"), -float("inf"))

        for threshold in thresholds:
            predictions = (probabilities > threshold).astype(np.int64)
            sensitivity = (predictions[labels == 1] == 1).mean()
            specificity = (predictions[labels == 0] == 0).mean()
            balanced_accuracy = 0.5 * (sensitivity + specificity)
            plain_accuracy = (predictions == labels).mean()
            primary_score = (
                balanced_accuracy
                if self.threshold_metric == "balanced_accuracy"
                else plain_accuracy
            )
            key = (primary_score, plain_accuracy, -abs(threshold - 0.5))
            if key > best_key:
                best_key = key
                best_threshold = float(threshold)

        return best_threshold

    def classification_metrics(self, labels, probabilities, threshold, acc_meter):
        labels = np.asarray(labels, dtype=np.int64)
        probabilities = np.asarray(probabilities)
        predictions = (probabilities > threshold).astype(np.int64)
        accuracy_value = 100.0 * (predictions == labels).mean()
        acc_meter.update_with_weight(accuracy_value, labels.size)

        auc = roc_auc_score(labels, probabilities)
        metric = precision_recall_fscore_support(
            labels, predictions, average="micro", zero_division=0
        )
        report = classification_report(
            labels, predictions, output_dict=True, zero_division=0
        )
        specificity = report.get("0", {}).get("recall", 0.0)
        sensitivity = report.get("1", {}).get("recall", 0.0)
        return [auc] + list(metric) + [specificity, sensitivity]

    def test_per_epoch(self, dataloader, loss_meter, acc_meter, threshold=0.5):
        labels = []
        probabilities = []
        self.model.eval()

        with torch.no_grad():
            for time_series, node_feature, label, site in dataloader:
                time_series = time_series.cuda()
                node_feature = node_feature.cuda()
                label = label.long().cuda()
                output = self.model(time_series, node_feature)

                loss = self.loss_fn(output, label)
                loss_meter.update_with_weight(loss.item(), label.shape[0])
                probabilities += F.softmax(output, dim=1)[:, 1].tolist()
                labels += label.tolist()

        metrics = self.classification_metrics(
            labels, probabilities, threshold, acc_meter
        )
        return metrics, np.asarray(labels), np.asarray(probabilities)

    def save_attention_weights(self):
        pass

    def generate_save_learnable_matrix(self):
        learable_matrixs = []
        labels = []

        for time_series, node_feature, label, site in self.train_dataloader:
            label = label.long()
            time_series, node_feature, label = time_series.cuda(), node_feature.cuda(), label.cuda()
            learable_matrix = self.model(time_series, node_feature)

            learable_matrixs.append(learable_matrix.cpu().detach().numpy())
            labels += label.tolist()

        self.save_path.mkdir(exist_ok=True, parents=True)
        np.save(self.save_path/"learnable_matrix.npy", {'matrix': np.vstack(
            learable_matrixs), "label": np.array(labels)}, allow_pickle=True)

    def save_result(self, results: torch.Tensor):
        self.save_path.mkdir(exist_ok=True, parents=True)
        np.save(self.save_path/"training_process.npy",
                results, allow_pickle=True)
        torch.save(self.model.state_dict(), self.save_path/"model.pt")

    def train(self):
        training_process = []
        self.current_step = 0
        best_val_AUC = 0
        best_selection_score = -float("inf")
        best_test_acc = 0
        best_test_AUC = 0
        best_test_sen = 0
        best_test_spec = 0
        best_model_state = None
        best_threshold = 0.5
        val_accuracy_history = []

        for epoch in range(self.epochs):
            self.reset_meters()
            self.train_per_epoch(self.optimizers[0], self.lr_schedulers[0])
            val_result, val_labels, val_probabilities = self.test_per_epoch(
                self.val_dataloader, self.val_loss, self.val_accuracy
            )
            decision_threshold = 0.5
            if self.tune_decision_threshold:
                decision_threshold = self.find_decision_threshold(
                    val_labels, val_probabilities
                )
                self.val_accuracy.reset()
                val_result = self.classification_metrics(
                    val_labels, val_probabilities, decision_threshold, self.val_accuracy
                )
            test_result, _, _ = self.test_per_epoch(
                self.test_dataloader, self.test_loss, self.test_accuracy,
                threshold=decision_threshold
            )
            val_accuracy_history.append(self.val_accuracy.avg)
            smoothed_val_accuracy = np.mean(
                val_accuracy_history[-self.selection_smoothing_window:]
            )

            self.logger.info("=" * 60)
            self.logger.info(f"Epoch {epoch}")
            self.logger.info(f"Total Loss    : {self.train_loss.avg:.4f}")
            self.logger.info("=" * 60)

            self.logger.info(" | ".join([
                f'Epoch[{epoch}/{self.epochs}]',
                f'Train Loss:{self.train_loss.avg: .3f}',
                f'Train Accuracy:{self.train_accuracy.avg: .3f}%',
                f'Test Loss:{self.test_loss.avg: .3f}',
                f'Test Accuracy:{self.test_accuracy.avg: .3f}%',
                f'Test AUC:{test_result[0]:.4f}',
                f'Val Accuracy:{self.val_accuracy.avg: .3f}',
                f'Val Loss{self.val_loss.avg: .3f}',
                f'Val AUC:{val_result[0]:.4f}',
                f'Test Sen:{test_result[-1]:.4f}',
                f'LR:{self.lr_schedulers[0].lr:.5f}'
            ]))

            wandb.log({
                "Train Loss": self.train_loss.avg,
                "Train Accuracy": self.train_accuracy.avg,
                "Test Loss": self.test_loss.avg,
                "Test Accuracy": self.test_accuracy.avg,
                "Test AUC": test_result[0],
                "Val Loss": self.val_loss.avg,
                "Val Accuracy": self.val_accuracy.avg,
                "Val AUC": val_result[0],
                "Test Sensitivity": test_result[-1],
                "Test Specificity": test_result[-2],
                "micro F1": test_result[-4],
                "micro recall": test_result[-5],
                "micro precision": test_result[-6],
                "Val Accuracy Smoothed": smoothed_val_accuracy
            })

            selection_scores = {
                "val_auc": val_result[0],
                "val_accuracy": smoothed_val_accuracy,
                "val_loss": -self.val_loss.avg,
            }
            current_selection_score = selection_scores.get(self.selection_metric, val_result[0])

            if current_selection_score > best_selection_score:
                best_selection_score = current_selection_score
                best_val_AUC = val_result[0]
                best_test_acc =  self.test_accuracy.avg
                best_test_AUC =  test_result[0]
                best_test_sen = test_result[-1]
                best_test_spec = test_result[-2]
                best_threshold = decision_threshold
                best_model_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in self.model.state_dict().items()
                }
                wandb.run.summary["Best Test Accuracy"] = self.test_accuracy.avg
                wandb.run.summary["Best Test AUC"] = test_result[0]
                wandb.run.summary["Best Val AUC"] = val_result[0]
                wandb.run.summary["Best Val Accuracy"] = self.val_accuracy.avg
                wandb.run.summary["Best Test Sensitivity"] = test_result[-1]
                wandb.run.summary["Best Test Specificity"] = test_result[-2]
                wandb.run.summary["Selection Metric"] = self.selection_metric
                wandb.run.summary["Decision Threshold"] = decision_threshold

            training_process.append({
                "Epoch": epoch,
                "Train Loss": self.train_loss.avg,
                "Train Accuracy": self.train_accuracy.avg,
                "Test Loss": self.test_loss.avg,
                "Test Accuracy": self.test_accuracy.avg,
                "Test AUC": test_result[0],
                "Test Sensitivity": test_result[-1],
                "Test Specificity": test_result[-2],
                "micro F1": test_result[-4],
                "micro recall": test_result[-5],
                "micro precision": test_result[-6],
                "Val AUC": val_result[0],
                "Val Loss": self.val_loss.avg,
                "Val Accuracy": self.val_accuracy.avg,
                "Decision Threshold": decision_threshold,
                "Val Accuracy Smoothed": smoothed_val_accuracy,
            })

        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            self.logger.info(
                f"Restored best model with decision threshold {best_threshold:.3f}"
            )

        if self.save_attn_weights:
            self.save_attention_weights()

        if self.save_learnable_graph:
            self.generate_save_learnable_matrix()

        self.save_result(training_process)
        return [best_test_acc, best_test_AUC, best_test_sen, best_test_spec]