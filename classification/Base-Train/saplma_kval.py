# End-to-end best hidden layer selection for SAPLMA feature-based classification.
# For each (benchmark, role) pair, iterate over 8 candidate layers, train a classifier,
# pick the layer with the highest validation performance, and write results to config.json.
import os
import sys
import json
import torch
import argparse
sys.path.append('../../')
from model.model_hidden import Hidden_Trainer
from model.funcs import *

parser = argparse.ArgumentParser()
parser.add_argument('--llm', default='Llama-3.1-8B-Instruct', type=str)
parser.add_argument('--device', default=0, type=int)
parser.add_argument('--batch_size', default=128, type=int)
parser.add_argument('--lr', default=1e-4, type=float)
parser.add_argument('--seed', default=43, type=int)
args = parser.parse_args()
llm = args.llm
device_id = args.device
batch_size = args.batch_size
lr = args.lr
set_seed(args.seed)

device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else 'cpu')
config_path = '../../model/config.json'
config = json.load(open(config_path, 'r'))
llm_dim = config['llm_hidden_dim'][llm]
mlp_hidden_dims = [256, 128, 64]
dropout = 0.1
epoch_num = 100

result_menu = '../../results/Base/saplma_kval/'
os.makedirs(result_menu, exist_ok=True)

bench_set = ['trivia_qa', 'mmlu', 'nq_open', 'halueval']
layers_config = {}

for role in ['R', 'E']:
    for bench in bench_set:
        print(f'\n===== LLM: {llm} | Bench: {bench} | Role: {role} =====')
        # Load SAPLMA hidden-state features
        hidden_info_RE = torch.load(f'../../feature/saplma/{bench}/{llm}/saplma-RE.pt')

        model_path = f"{result_menu}/models/{llm}/{bench}/ckpt-{role}.pt"
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        log_path = f"{result_menu}/logs/{llm}/{bench}/log-{role}.txt"
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        tb_dir = f"{result_menu}/tb/{llm}/{bench}/{role}/"
        os.makedirs(tb_dir, exist_ok=True)
        metrics_path = f"{result_menu}/metrics/{llm}/{bench}/metrics-{role}.jsonl"
        os.makedirs(os.path.dirname(metrics_path), exist_ok=True)

        val_max = 0.0
        best_layer = 0
        for layer_id in range(8):
            train_loader, label_weight_R, label_weight_E, label_weight_RE = hidden_loader_unify(device, hidden_info_RE, layer_id, layer_id, batch_size, split='train', shfl=True)
            val_loader = hidden_loader_unify(device, hidden_info_RE, layer_id, layer_id, batch_size, split='val', shfl=False)
            test_loader = hidden_loader_unify(device, hidden_info_RE, layer_id, layer_id, batch_size, split='test', shfl=False)
            lw = label_weight_R if role == 'R' else label_weight_E
            trainer = Hidden_Trainer(device, train_loader, val_loader, epoch_num, lr,
                                    llm_dim, mlp_hidden_dims, dropout,
                                    lw, role,
                                    model_path, log_path, tb_dir)
            last_epoch = trainer.train(patience=10)
            val_metrics = trainer.test(val_loader, need_score=False)
            val_acc, val_f1, val_auc = val_metrics['accuracy'], val_metrics['f1'], val_metrics['auroc']
            test_metrics = trainer.test(test_loader, need_score=False)
            test_acc, test_f1, test_auc = test_metrics['accuracy'], test_metrics['f1'], test_metrics['auroc']
            record = {
                'layer_id': layer_id,
                'val_acc': val_acc,
                'val_f1': val_f1,
                'val_auc': val_auc,
                'test_acc': test_acc,
                'test_f1': test_f1,
                'test_auc': test_auc,
                'last_epoch': last_epoch,
            }
            with open(metrics_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(record, indent=4, ensure_ascii=False) + '\n')

            # Select best layer by validation AUROC
            val_eff = val_auc
            if val_eff > val_max:
                val_max = val_eff
                best_layer = layer_id

        layers_config[f'{llm}--{bench}--{role}'] = int(best_layer)
        print(f'  -> Best layer: {best_layer}')

# Write best layer IDs into config.json
print(f'\n===== Writing best hidden layer IDs to {config_path} =====')
config = json.load(open(config_path, 'r'))
if 'best_hidden_lyid' not in config:
    config['best_hidden_lyid'] = {}
config['best_hidden_lyid'].update(layers_config)
with open(config_path, 'w', encoding='utf-8') as f:
    json.dump(config, f, indent=4, ensure_ascii=False)
print('Done.')
