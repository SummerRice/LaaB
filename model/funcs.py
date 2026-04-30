import os
import json
import math
import random
import torch
import torch.nn as nn
from collections import Counter
import numpy as np
import torch.nn.functional as F 
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, TensorDataset, Subset
from model.model_hidden import DictDataset_Hidden
from model.model_prob import DictDataset_Prob
from model.model_attn import DictDataset_Attn

def set_seed(seed=43):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Compute class-balanced label weights for the classifier
def label_weight_multi(labels, num_classes):
    sample_num = len(labels)
    counts = Counter(labels.tolist())
    class_counts = torch.tensor([counts.get(i, 0) for i in range(num_classes)], dtype=torch.float32)
    label_weights = sample_num / (num_classes * class_counts)
    return label_weights


# Hidden Loader functions (SAPLMA/LapEigvals/TSV)
def hidden_loader_unify(device, hidden_info, lyid_R, lyid_E, batch_size, split='test', shfl=False):
    # Store batch data in dict format
    # label-R, label-E, label-RE
    R_labels = torch.tensor([i['R-label'] for i in hidden_info[split]])
    E_labels = torch.tensor([i['E-label'] for i in hidden_info[split]])
    RE_labels = (R_labels * 2 + E_labels)
    R_labels, E_labels, RE_labels = R_labels.to(device), E_labels.to(device), RE_labels.to(device)
    # rep-R, rep-E
    R_hiddens = torch.stack([i['R-hidden'] for i in hidden_info[split]])
    E_hiddens = torch.stack([i['E-hidden'] for i in hidden_info[split]])
    R_hiddens = R_hiddens[:, lyid_R, :]
    E_hiddens = E_hiddens[:, lyid_E, :]
    R_hiddens, E_hiddens = R_hiddens.to(device), E_hiddens.to(device)
    # Build dict-style dataset
    Dataset = DictDataset_Hidden(R_hiddens, E_hiddens, R_labels, E_labels)
    dataloader = DataLoader(Dataset, batch_size=batch_size, shuffle=shfl)
    if split == 'train':
        return dataloader, label_weight_multi(R_labels, num_classes=2), label_weight_multi(E_labels, num_classes=2), label_weight_multi(RE_labels, num_classes=4)
    else:
        return dataloader
    
def LapEigval_loader_unify(device, Lap_info, batch_size, split='test', shfl=False):
    R_labels = torch.tensor([i['R-label'] for i in Lap_info[split]])
    E_labels = torch.tensor([i['E-label'] for i in Lap_info[split]])
    RE_labels = (R_labels * 2 + E_labels)
    R_labels, E_labels, RE_labels = R_labels.to(device), E_labels.to(device), RE_labels.to(device)    
    # LapEigvals_R
    R_LapEigvals = torch.from_numpy(np.stack([i['LapEigvals_R'] for i in Lap_info[split]])).to(device)
    E_LapEigvals = torch.from_numpy(np.stack([i['LapEigvals_E'] for i in Lap_info[split]])).to(device)
    # Build dict-style dataset
    Dataset = DictDataset_Hidden(R_LapEigvals, E_LapEigvals, R_labels, E_labels)
    dataloader = DataLoader(Dataset, batch_size=batch_size, shuffle=shfl)
    if split == 'train':
        return dataloader, label_weight_multi(R_labels, num_classes=2), label_weight_multi(E_labels, num_classes=2), label_weight_multi(RE_labels, num_classes=4)
    else:
        return dataloader
    
def Tsv_loader_unify(device, Tsv_info, batch_size, split='test', shfl=False):
    R_labels = torch.tensor([i['R-label'] for i in Tsv_info[split]])
    E_labels = torch.tensor([i['E-label'] for i in Tsv_info[split]])
    RE_labels = (R_labels * 2 + E_labels)
    R_labels, E_labels, RE_labels = R_labels.to(device), E_labels.to(device), RE_labels.to(device)    
    # Tsv_R
    R_Tsv = torch.stack([i['R-Tsv'] for i in Tsv_info[split]]).to(device)
    E_Tsv = torch.stack([i['E-Tsv'] for i in Tsv_info[split]]).to(device)
    # Build dict-style dataset
    Dataset = DictDataset_Hidden(R_Tsv, E_Tsv, R_labels, E_labels)
    dataloader = DataLoader(Dataset, batch_size=batch_size, shuffle=shfl)
    if split == 'train':
        return dataloader, label_weight_multi(R_labels, num_classes=2), label_weight_multi(E_labels, num_classes=2), label_weight_multi(RE_labels, num_classes=4)
    else:
        return dataloader


# Prob Loader functions (Logits Lens)    
def ll_pad(prob_feat):
    features_pad = pad_sequence(prob_feat, batch_first=True)
    lengths = torch.tensor([f.shape[0] for f in prob_feat])
    masks = torch.arange(features_pad.shape[1])[None, :] < lengths[:, None]
    masks = masks
    return features_pad, masks

def prob_loader_unify(device, prob_info, batch_size, split='test', shfl=False):
    # label-R, label-E, label-RE, label-YN
    R_labels = torch.tensor([i['R-label'] for i in prob_info[split]])
    E_labels = torch.tensor([i['E-label'] for i in prob_info[split]])
    RE_labels = (R_labels * 2 + E_labels)
    YN_labels = torch.where(R_labels == E_labels, torch.tensor(1), torch.tensor(-1))
    R_labels, E_labels, RE_labels, YN_labels = R_labels.to(device), E_labels.to(device), RE_labels.to(device), YN_labels.to(device)
    # feat-R, feat-E
    R_probs = [i['R-prob'] for i in prob_info[split]]
    R_probs, R_masks = ll_pad(R_probs)
    R_probs, R_masks = R_probs.to(device), R_masks.to(device)
    E_probs_yes = torch.stack([i['E-prob-yes'] for i in prob_info[split]]).to(device)
    E_probs_yes = -torch.log(E_probs_yes.to(torch.float32) + 1e-10)
    E_probs_no = torch.stack([i['E-prob-no'] for i in prob_info[split]]).to(device)
    E_probs_no = -torch.log(E_probs_no.to(torch.float32) + 1e-10)
    E_probs_out = torch.where(YN_labels.unsqueeze(1) == 1, E_probs_yes, E_probs_no)
    E_probs_dif = (E_probs_yes - E_probs_no) * YN_labels.unsqueeze(1)
    E_probs = torch.cat([E_probs_out, E_probs_dif], dim=1)
    # Build dict-style dataset
    Dataset = DictDataset_Prob(R_probs, E_probs, R_masks, R_labels, E_labels)
    dataloader = DataLoader(Dataset, batch_size=batch_size, shuffle=shfl)
    if split == 'train':
        return dataloader, label_weight_multi(R_labels, num_classes=2), label_weight_multi(E_labels, num_classes=2), label_weight_multi(RE_labels, num_classes=4)
    else:
        return dataloader


# Attention Loader functions (Lookback Lens)    
def symmetric_kl_divergence(p, q, eps=1e-8):
    # Normalize
    p = (p + eps) / (p.sum(dim=-1, keepdim=True) + eps)
    q = (q + eps) / (q.sum(dim=-1, keepdim=True) + eps)
    # KL(P||Q) + KL(Q||P)
    kl_pq = F.kl_div(p.log(), q, reduction='none')
    kl_qp = F.kl_div(q.log(), p, reduction='none')
    return (kl_pq + kl_qp).sum(dim=-1)

def attn_tophead(device, attn_info_train, role='R', TopP=0.85):
    attns = [i[f'{role}-attn'] for i in attn_info_train]   # (N, part_num, layer_num, head_num)
    labels = [i[f'{role}-label'] for i in attn_info_train]
    attns_real = [attn for attn, label in zip(attns, labels) if label == 1]
    attns_fake = [attn for attn, label in zip(attns, labels) if label == 0]
    attns_real_mean = torch.mean(torch.stack(attns_real).to(device), dim=0)  # (part_num, layer_num, head_num)
    attns_fake_mean = torch.mean(torch.stack(attns_fake).to(device), dim=0)  # (part_num, layer_num, head_num)
    # (part_num, layer_num, head_num) -> (layer_num*head_num, part_num)
    attns_real = attns_real_mean.permute(1, 2, 0).reshape(-1, attns_real_mean.shape[0])
    attns_fake = attns_fake_mean.permute(1, 2, 0).reshape(-1, attns_fake_mean.shape[0])
    # Compute symmetric KL divergence
    skl_divs = symmetric_kl_divergence(attns_real.to(torch.float32), attns_fake.to(torch.float32))  # (layer_num*head_num,)
    sorted_divs, sorted_indices = torch.sort(skl_divs, descending=True)
    cum_divs = torch.cumsum(sorted_divs, dim=0)
    total_div = cum_divs[-1]
    num_top_heads = (cum_divs / total_div < TopP).sum().item() + 1
    top_head_indices = sorted_indices[:num_top_heads]
    return top_head_indices.detach()  # Return indices of top attention heads

def attn_loader_unify(device, attn_info, topheads_R, topheads_E, batch_size, split='test', shfl=False):
    R_labels = torch.tensor([i['R-label'] for i in attn_info[split]])
    E_labels = torch.tensor([i['E-label'] for i in attn_info[split]])
    RE_labels = (R_labels * 2 + E_labels)
    R_labels, E_labels, RE_labels = R_labels.to(device), E_labels.to(device), RE_labels.to(device)
    R_attns = torch.stack([i['R-attn'] for i in attn_info[split]]).to(device)  # (N, part_num, layer_num, head_num)
    E_attns = torch.stack([i['E-attn'] for i in attn_info[split]]).to(device)  # (N, part_num, layer_num, head_num)
    # (N, part_num, layer_num, head_num) -> (N, layer_num*head_num, part_num)
    R_attns = R_attns.permute(0, 2, 3, 1).reshape(R_attns.shape[0], -1, R_attns.shape[1])
    E_attns = E_attns.permute(0, 2, 3, 1).reshape(E_attns.shape[0], -1, E_attns.shape[1])
    R_attns = R_attns[:, topheads_R, :]
    E_attns = E_attns[:, topheads_E, :]
    # (N, tophead_num, part_num) -> (N, tophend_num * part_num)
    R_attns = R_attns.reshape(R_attns.shape[0], -1)
    E_attns = E_attns.reshape(E_attns.shape[0], -1)
    # Build dict-style dataset
    Dataset = DictDataset_Attn(R_attns, E_attns, R_labels, E_labels)
    dataloader = DataLoader(Dataset, batch_size=batch_size, shuffle=shfl)
    if split == 'train':
        return dataloader, label_weight_multi(R_labels, num_classes=2), label_weight_multi(E_labels, num_classes=2), label_weight_multi(RE_labels, num_classes=4)
    else:
        return dataloader