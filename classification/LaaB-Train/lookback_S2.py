# LaaB Stage-2 (S2) training for LookBack Lens attention features.
# Load S1 checkpoints as initialization, then fine-tune on the joint task.
import os
import sys
import json
import torch
import argparse
sys.path.append('../../')
from model.model_attn import Attn_Trainer_LaaB_S2
from model.funcs import *

parser = argparse.ArgumentParser()
parser.add_argument('--llm', default='Llama-3.1-8B-Instruct', type=str)
parser.add_argument('--device', default=0, type=int)
parser.add_argument('--batch_size', default=128, type=int)
parser.add_argument('--lr', default=1e-6, type=float)
parser.add_argument('--seed', default=43, type=int)
args = parser.parse_args()
llm = args.llm
device_id = args.device
batch_size = args.batch_size
lr = args.lr
set_seed(args.seed)

device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else 'cpu')
mlp_hidden_dims = [256, 128, 64]
dropout = 0.1
epoch_num = 500
score_part = {'R': 4, 'E': 6}

result_menu = f'../../results/LaaB_S2/lookback/'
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

    model_path = f"{result_menu}/models/{llm}/{bench}/ckpt.pt"
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    log_path = f"{result_menu}/logs/{llm}/{bench}/log.txt"
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    tb_dir = f"{result_menu}/tb/{llm}/{bench}/"
    os.makedirs(tb_dir, exist_ok=True)
    metrics_path = f"{result_menu}/metrics/{llm}/{bench}/metrics.jsonl"
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)

    attn_dim_R = len(topheads_R) * score_part['R']
    attn_dim_E = len(topheads_E) * score_part['E']
    trainer = Attn_Trainer_LaaB_S2(device, train_loader, val_loader, epoch_num, lr,
                                attn_dim_R, attn_dim_E, mlp_hidden_dims, dropout,
                                label_weight_R, label_weight_E, label_weight_RE,
                                model_path, log_path, tb_dir)
    # Load S1 checkpoints as initialization
    s1_model_path = model_path.replace('LaaB_S2', 'LaaB_S1')
    trainer.model_R.load_state_dict(torch.load(s1_model_path.replace('.pt', '-R.pt'), map_location=device))
    trainer.model_E.load_state_dict(torch.load(s1_model_path.replace('.pt', '-E.pt'), map_location=device))
    # Fine-tune on joint task
    last_epoch = trainer.train_laab_s2(patience=10)
    trainer.model_R.load_state_dict(torch.load(model_path.replace('.pt', '-R.pt'), map_location=device))
    trainer.model_E.load_state_dict(torch.load(model_path.replace('.pt', '-E.pt'), map_location=device))
    val_metrics = trainer.test_laab_s2(val_loader, 'R', need_score=False)
    test_metrics = trainer.test_laab_s2(test_loader, 'R', need_score=False)
    val_acc_R, val_f1_R = val_metrics['accuracy'], val_metrics['f1']
    acc_R, f1_R = test_metrics['accuracy'], test_metrics['f1']
    metrics = {
        'lr': lr,
        'val_acc_R': val_acc_R,
        'val_f1_R': val_f1_R,
        'test_acc_R': acc_R,
        'test_f1_R': f1_R,
        'last_epoch': last_epoch,
    }
    print(metrics)
    with open(metrics_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(metrics, indent=4, ensure_ascii=False) + '\n')