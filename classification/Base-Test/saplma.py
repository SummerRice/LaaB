# Baseline testing for SAPLMA hidden-state features.
# Load the best checkpoint from training, evaluate on test set,
# and export metrics to an Excel file.
import os
import sys
import json
import torch
import argparse
import pandas as pd
sys.path.append('../../')
from model.model_hidden import Hidden_Trainer
from model.funcs import *

parser = argparse.ArgumentParser()
parser.add_argument('--llm', default='Llama-3.1-8B-Instruct', type=str)
parser.add_argument('--device', default=0, type=int)
parser.add_argument('--batch_size', default=128, type=int)
parser.add_argument('--lr', default=1e-4, type=float)
parser.add_argument('--seed', default=43, type=int)
parser.add_argument('--role', default='R', type=str, choices=['R', 'E'])
args = parser.parse_args()
llm = args.llm
device_id = args.device
batch_size = args.batch_size
lr = args.lr
role = args.role
set_seed(args.seed)

device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else 'cpu')
config = json.load(open('../../model/config.json', 'r'))
llm_dim = config['llm_hidden_dim'][llm]
mlp_hidden_dims = [256, 128, 64]
dropout = 0.1
epoch_num = 500

result_menu = f'../../results/Base/saplma/'

bench_set = ['trivia_qa', 'mmlu', 'nq_open', 'halueval']
metrics_set = {}
for bench in bench_set:
    # Load SAPLMA hidden-state features
    hidden_info_RE = torch.load(f'../../feature/saplma/{bench}/{llm}/saplma-RE.pt')
    lyid_R = config['best_hidden_lyid'][f'{llm}--{bench}--R']
    lyid_E = config['best_hidden_lyid'][f'{llm}--{bench}--E']
    train_loader, label_weight_R, label_weight_E, label_weight_RE = hidden_loader_unify(device, hidden_info_RE, lyid_R, lyid_E, batch_size, split='train', shfl=True)
    val_loader = hidden_loader_unify(device, hidden_info_RE, lyid_R, lyid_E, batch_size, split='val', shfl=False)
    test_loader = hidden_loader_unify(device, hidden_info_RE, lyid_R, lyid_E, batch_size, split='test', shfl=False)
    print(f"Feature loaded for {bench}")

    model_path = f"{result_menu}/models/{llm}/{bench}/ckpt-{role}.pt"
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    log_path = f"{result_menu}/logs/{llm}/{bench}/log-{role}.txt"
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    tb_dir = f"{result_menu}/tb/{llm}/{bench}/{role}/"
    os.makedirs(tb_dir, exist_ok=True)

    lw = label_weight_R if role == 'R' else label_weight_E
    trainer = Hidden_Trainer(device, train_loader, val_loader, epoch_num, lr,
                            llm_dim, mlp_hidden_dims, dropout,
                            lw, role,
                            model_path, log_path, tb_dir)
    trainer.model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"Model loaded for {bench}")

    test_metrics = trainer.test(test_loader, need_score=False)
    test_acc, test_f1 = test_metrics['accuracy'], test_metrics['f1']
    test_auc = test_metrics['auroc']
    detail_f1 = test_metrics['detail_f1']
    prec, recall = test_metrics['precision'], test_metrics['recall']
    metrics_set[bench] = {
        'mac-f1': test_f1,
        'acc': test_acc,
        'f1_0': detail_f1[0],
        'f1_1': detail_f1[1],
        'prec_0': prec[0],
        'prec_1': prec[1],
        'recall_0': recall[0],
        'recall_1': recall[1],
        'auroc': test_auc
    }

# Export metrics as a percentage table to Excel
exl_path = f"{result_menu}/test/{llm}/metrics-{role}.xlsx"
os.makedirs(os.path.dirname(exl_path), exist_ok=True)
df = pd.DataFrame.from_dict(metrics_set, orient='index')
df = df * 100
df = df.round(2)
df.to_excel(exl_path)