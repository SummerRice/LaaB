# LaaB Stage-1 (S1) training for SAPLMA hidden-state features.
# For each benchmark, grid-search over (lr_R, lr_E) pairs,
# train the mutual classifier, and save the best checkpoint.
import os
import sys
import copy
import json
import torch
import argparse
sys.path.append('../../')
from model.model_hidden import Hidden_Trainer_LaaB_S1
from model.funcs import *

parser = argparse.ArgumentParser()
parser.add_argument('--llm', default='Llama-3.1-8B-Instruct', type=str)
parser.add_argument('--device', default=0, type=int)
parser.add_argument('--batch_size', default=128, type=int)
parser.add_argument('--seed', default=43, type=int)
args = parser.parse_args()
llm = args.llm
device_id = args.device
batch_size = args.batch_size
set_seed(args.seed)

device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else 'cpu')
config = json.load(open('../../model/config.json', 'r'))
llm_dim = config['llm_hidden_dim'][llm]
mlp_hidden_dims = [256, 128, 64]
dropout = 0.1
epoch_num = 500
lr_list = [1e-4, 5e-4, 1e-3, 5e-3]

result_menu = f'../../results/LaaB_S1/saplma/'
os.makedirs(result_menu, exist_ok=True)

bench_set = ['trivia_qa', 'mmlu', 'nq_open', 'halueval']
for bench in bench_set:
    hidden_info_RE = torch.load(f'../../feature/saplma/{bench}/{llm}/saplma-RE.pt')
    lyid_R = config['best_hidden_lyid'][f'{llm}--{bench}--R']
    lyid_E = config['best_hidden_lyid'][f'{llm}--{bench}--E']
    train_loader, label_weight_R, label_weight_E, label_weight_RE = hidden_loader_unify(device, hidden_info_RE, lyid_R, lyid_E, batch_size, split='train', shfl=True)
    val_loader = hidden_loader_unify(device, hidden_info_RE, lyid_R, lyid_E, batch_size, split='val', shfl=False)
    test_loader = hidden_loader_unify(device, hidden_info_RE, lyid_R, lyid_E, batch_size, split='test', shfl=False)

    model_path = f"{result_menu}/models/{llm}/{bench}/ckpt.pt"
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    log_path = f"{result_menu}/logs/{llm}/{bench}/log.txt"
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    tb_dir = f"{result_menu}/tb/{llm}/{bench}/"
    os.makedirs(tb_dir, exist_ok=True)
    metrics_path = f"{result_menu}/metrics/{llm}/{bench}/metrics.jsonl"
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)

    ckpt_R_best_valid = None
    ckpt_E_best_valid = None
    val_max = 0.0
    for lr_R in lr_list:
        for lr_E in lr_list:
            lr = [lr_R, lr_E]
            trainer = Hidden_Trainer_LaaB_S1(device, train_loader, val_loader, epoch_num, lr,
                                            llm_dim, mlp_hidden_dims, dropout,
                                            label_weight_R, label_weight_E,
                                            model_path, log_path, tb_dir)
            last_epoch_R, last_epoch_E = trainer.train_laab_s1(patience=10)

            trainer.model_R.load_state_dict(torch.load(model_path.replace('.pt', '-R.pt'), map_location=device))
            trainer.model_E.load_state_dict(torch.load(model_path.replace('.pt', '-E.pt'), map_location=device))
            val_metrics = trainer.test_laab_s1(val_loader, role='R', need_score=False)
            test_metrics = trainer.test_laab_s1(test_loader, role='R', need_score=False)
            val_acc_R, val_f1_R = val_metrics['accuracy'], val_metrics['f1']
            acc_R, f1_R = test_metrics['accuracy'], test_metrics['f1']
            metrics = {
                'lr': lr,
                'val_acc_R': val_acc_R,
                'val_f1_R': val_f1_R,
                'test_acc_R': acc_R,
                'test_f1_R': f1_R,
                'last_epoch_R': last_epoch_R,
                'last_epoch_E': last_epoch_E,
            }
            with open(metrics_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(metrics, indent=4, ensure_ascii=False) + '\n')
            # Keep the best validation checkpoint for both model_R and model_E (by F1 score)
            val_eff = val_f1_R
            if val_eff > val_max:
                val_max = val_eff
                ckpt_R_best_valid = copy.deepcopy(trainer.model_R.state_dict())
                ckpt_E_best_valid = copy.deepcopy(trainer.model_E.state_dict())

    # Save the best validation checkpoints
    assert ckpt_R_best_valid is not None and ckpt_E_best_valid is not None, \
        f"No valid checkpoint found for {bench} with {llm}!"
    torch.save(ckpt_R_best_valid, model_path.replace('.pt', '-R.pt'))
    torch.save(ckpt_E_best_valid, model_path.replace('.pt', '-E.pt'))