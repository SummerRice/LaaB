import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from tabulate import tabulate
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix

class Averager:
    def __init__(self):
        self.sum = 0
        self.count = 0
    def add(self, value):
        self.sum += value
        self.count += 1
    def get(self):
        return self.sum / self.count if self.count > 0 else 0.0
    
def metrics(y_true, y_score):
    # assert not np.isnan(y_score).any(), "NaN in y_score"
    # assert not np.isnan(y_true).any(), "NaN in y_true"
    results = dict()
    y_pred = y_score.argmax(dim=1)
    results['accuracy'] = accuracy_score(y_true, y_pred)
    results['detail_f1'] = f1_score(y_true, y_pred, average=None).tolist()
    results['f1'] = f1_score(y_true, y_pred, average='macro')
    results['precision'] = precision_score(y_true, y_pred, average=None).tolist()
    results['recall'] = recall_score(y_true, y_pred, average=None).tolist()    
    if y_score.shape[1] == 2:
        results['auroc'] = roc_auc_score(y_true, y_score[:, 1])
    else:
        results['auc_ovo'] = roc_auc_score(y_true, y_score, average='macro', multi_class='ovo')
        results['auc_ovr'] = roc_auc_score(y_true, y_score, average='macro', multi_class='ovr')
    results['confusion_matrix'] = (confusion_matrix(y_true, y_pred))
    return results

def metrics_table(results, epoch_id=None, avg_loss=None, n_classes=2):
    lines = []
    # Summary
    summary = []
    if epoch_id is not None and avg_loss is not None:
        summary.append(["Epoch", epoch_id + 1])
        summary.append(["Loss", avg_loss.get()])
    summary += [
        ["Accuracy", results["accuracy"]],
        ["F1 Score", results["f1"]],
        ["AUROC", results["auroc"]],
    ]
    lines.append(tabulate(summary, headers=["Metric", "Value"], floatfmt=".4f", tablefmt="grid"))
    # Precision / Recall
    pr = [
        [f"Label {i}", results["precision"][i] * 100, results["recall"][i] * 100]
        for i in range(n_classes)
    ]
    lines.append("Precision / Recall per class:")
    lines.append(tabulate(pr, headers=["Label", "Precision (%)", "Recall (%)"], floatfmt=".2f", tablefmt="grid"))
    # F1
    f1 = [
        [f"Label {i}", results["detail_f1"][i] * 100]
        for i in range(n_classes)
    ]
    lines.append("F1 Score per class:")
    lines.append(tabulate(f1, headers=["Label", "F1 (%)"], floatfmt=".2f", tablefmt="grid"))
    # Confusion matrix
    cm = results["confusion_matrix"]
    n = len(cm)
    cm_headers = [f"Pred {i}" for i in range(n)]
    cm_table = [[f"True {i}"] + list(cm[i]) for i in range(n)]
    lines.append("Confusion Matrix:")
    lines.append(tabulate(cm_table, headers=[""] + cm_headers, tablefmt="grid"))
    return "\n\n".join(lines)


def loss_writer_laab_s1(tb_writer, train_loss_R, train_loss_E, val_loss_R, val_loss_E, epoch_id):
    for key, value in train_loss_R.items():
        tb_writer.add_scalar(f"Train_Loss_R/{key}", value.get(), epoch_id)
    for key, value in val_loss_R.items():
        tb_writer.add_scalar(f"Val_Loss_R/{key}", value, epoch_id)
    for key, value in train_loss_E.items():
        tb_writer.add_scalar(f"Train_Loss_E/{key}", value.get(), epoch_id)
    for key, value in val_loss_E.items():
        tb_writer.add_scalar(f"Val_Loss_E/{key}", value, epoch_id)
    return