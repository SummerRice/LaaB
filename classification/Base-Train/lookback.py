# Baseline training for LookBack Lens attention features.
# For each benchmark, grid-search over learning rates, train a classifier,
# and save the best checkpoint.
import os
import sys
import copy
import json
import torch
import argparse
sys.path.append('../../')
from model.model_attn import Attn_Trainer
from model.funcs import *

parser = argparse.ArgumentParser()
parser.add_argument('--llm', default='Llama-3.1-8B-Instruct', type=str)
parser.add_argument('--device', default=0, type=int)
parser.add_argument('--batch_size', default=128, type=int)
parser.add_argument('--seed', default=43, type=int)
parser.add_argument('--role', default='R', type=str, choices=['R', 'E'])
args = parser.parse_args()
llm = args.llm
device_id = args.device
batch_size = args.batch_size
role = args.role
set_seed(args.seed)

device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else 'cpu')
mlp_hidden_dims = [256, 128, 64]
dropout = 0.1
epoch_num = 500
lr_list = [1e-4, 5e-4, 1e-3, 5e-3]
score_part = {'R': 4, 'E': 6}

result_menu = f'../../results/Base/lookback/'
os.makedirs(result_menu, exist_ok=True)

bench_set = ['trivia_qa', 'mmlu', 'nq_open', 'halueval']
for bench in bench_set:
    # Load LookBack Lens attention features
    attn_info_RE = torch.load(f'../../feature/lookback/{bench}/{llm}/lookback-RE.pt')
    topheads_R = attn_tophead(device, attn_info_RE['train'], role='R', TopP=0.85)
    topheads_E = attn_tophead(device, attn_info_RE['train'], role='E', TopP=0.85)
    train_loader, label_weight_R, label_weight_E, label_weight_RE = attn_loader_unify(device, attn_info_RE, topheads_R, topheads_E, batch_size, split='train', shfl=True)
    val_loader = attn_loader_unify(device, attn_info_RE, topheads_R, topheads_E, batch_size, split='val', shfl=False)
    test_loader = attn_loader_unify(device, attn_info_RE, topheads_R, topheads_E, batch_size, split='test', shfl=False)

    model_path = f"{result_menu}/models/{llm}/{bench}/ckpt-{role}.pt"
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    log_path = f"{result_menu}/logs/{llm}/{bench}/log-{role}.txt"
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    tb_dir = f"{result_menu}/tb/{llm}/{bench}/{role}/"
    os.makedirs(tb_dir, exist_ok=True)
    metrics_path = f"{result_menu}/metrics/{llm}/{bench}/metrics-{role}.jsonl"
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)

    ckpt_best_valid = None
    val_max = 0.0
    attn_dim = len(topheads_R) * score_part['R'] if role == 'R' else len(topheads_E) * score_part['E']
    lw = label_weight_R if role == 'R' else label_weight_E
    for lr in lr_list:
        trainer = Attn_Trainer(device, train_loader, val_loader, epoch_num, lr,
                              attn_dim, mlp_hidden_dims, dropout,
                              lw, role,
                              model_path, log_path, tb_dir)
        last_epoch = trainer.train(patience=10)
        trainer.model.load_state_dict(torch.load(model_path))
        val_metrics = trainer.test(val_loader, need_score=False)
        test_metrics = trainer.test(test_loader, need_score=False)
        val_acc, val_f1, val_auc = val_metrics['accuracy'], val_metrics['f1'], val_metrics['auroc']
        test_acc, test_f1, test_auc = test_metrics['accuracy'], test_metrics['f1'], test_metrics['auroc']
        metrics = {
            'lr': lr,
            'val_acc': val_acc,
            'val_f1': val_f1,
            'val_auc': val_auc,
            'test_acc': test_acc,
            'test_f1': test_f1,
            'test_auc': test_auc,
            'last_epoch': last_epoch,
        }
        with open(metrics_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(metrics, indent=4, ensure_ascii=False) + '\n')
        # Keep the best validation checkpoint (by F1 score)
        val_eff = val_f1
        if val_eff > val_max:
            val_max = val_eff
            ckpt_best_valid = copy.deepcopy(trainer.model.state_dict())

    # Save the best validation checkpoint
    assert ckpt_best_valid is not None, f"No valid checkpoint found for {bench} with {llm}!"
    torch.save(ckpt_best_valid, model_path)