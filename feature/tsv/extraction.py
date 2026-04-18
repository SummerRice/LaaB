import os
import json
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
import argparse
from types import SimpleNamespace
from train_utils import get_last_non_padded_token_rep, collate_fn
from transformers import AutoTokenizer, AutoModelForCausalLM
from llm_layers import add_tsv_layers, get_layers
import torch.nn.functional as F
from torch.cuda.amp import autocast

parser = argparse.ArgumentParser()
# llm_family options: Llama3_1, Qwen2_5, Mistral
# llm options: Llama-3.1-8B-Instruct, Llama-3.1-70B-Instruct, Qwen2.5-32B-Instruct, Mistral-7B-Instruct-v0.3
parser.add_argument('--llm_family', default='Llama3_1')
parser.add_argument('--llm', default='Llama-3.1-8B-Instruct')
parser.add_argument('--devices', type=str, default='0,1,2,3', help='Comma-separated device IDs for multi-GPU (e.g., "0,1,2,3")')
parser.add_argument('--batch_size', type=int, default=8)
parser.add_argument('--lam', type=float, default=5)
parser.add_argument('--lr', type=float, default=0.005)
args = parser.parse_args()

llm_family = args.llm_family
llm = args.llm
device_ids = args.devices
batch_size = args.batch_size
lam = args.lam
lr = args.lr
os.environ["CUDA_VISIBLE_DEVICES"] = device_ids
device = torch.device("cuda:0")
print(f"Using multi-GPU on devices: {device_ids}")

bench_set = ['trivia_qa', 'nq_open', 'halueval', 'mmlu']
LLM_MENU = "/data1/shared/LLMs/"  # Replace with your LLM storage path
LLM_PATH = LLM_MENU + llm

# TSV injection layer per model (approx. 1/4 depth for 8B/32B, 1/2 depth for 70B/7B)
str_layer_map = {
    'Llama-3.1-8B-Instruct': 8,
    'Llama-3.1-70B-Instruct': 40,
    'Qwen2.5-32B-Instruct': 16,
    'Mistral-7B-Instruct-v0.3': 16,
}
# Model name used by LlamaDecoderLayerWrapper for Qwen-specific self_attn handling
model_name_map = {
    'Llama-3.1-8B-Instruct': 'llama3.1-8B',
    'Llama-3.1-70B-Instruct': 'llama3.1-70B',
    'Qwen2.5-32B-Instruct': 'qwen2.5-32B',
    'Mistral-7B-Instruct-v0.3': 'mistral-7B',
}
str_layer = str_layer_map[llm]
model_name = model_name_map[llm]

# Select dtype based on model family (bfloat16 for Qwen, float16 for others)
if 'Qwen' in llm_family:
    model = AutoModelForCausalLM.from_pretrained(
        LLM_PATH,
        device_map="auto",
        low_cpu_mem_usage=True,
        torch_dtype=torch.bfloat16
    )
else:
    model = AutoModelForCausalLM.from_pretrained(
        LLM_PATH,
        device_map="auto",
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16
    )
tokenizer = AutoTokenizer.from_pretrained(LLM_PATH)

# Initialize TSV wrapper with dummy (zero) parameters
num_layers = model.config.num_hidden_layers
hidden_size = model.config.hidden_size
dummy_tsv = nn.ParameterList([nn.Parameter(torch.zeros(hidden_size)) for _ in range(num_layers)])
dummy_tsv.to(device)
tsv_args = SimpleNamespace(component='res', str_layer=str_layer, model_name=model_name)
add_tsv_layers(model, dummy_tsv, [lam], tsv_args)
model.eval()

# Get reference to the wrapped layer for TSV parameter swapping
layers = get_layers(model)
wrapper = layers[str_layer]

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, '../../data'))


def load_and_swap_tsv(role, bench):
    """Load trained TSV parameters for the given role/bench and swap into the model wrapper."""
    tsv_path = os.path.join(
        SCRIPT_DIR, f'saved_models-{role}', llm, bench,
        f'tsv_layer{str_layer}_lam{int(lam)}_lr{lr}.pt'
    )
    state_dict = torch.load(tsv_path, map_location='cpu')
    tsv_values = list(state_dict.values())
    tsv_param = tsv_values[str_layer]
    wrapper.tsv_layer.tsv = nn.Parameter(tsv_param.to(model.dtype).to(device))
    print(f"  Loaded {role}-TSV from {tsv_path}")


def run_inference(token_ids_list):
    """Run inference with the current TSV and collect last-token hidden states."""
    features = []
    num_samples = len(token_ids_list)
    for batch_start in tqdm(range(0, num_samples, batch_size), desc='  Infer'):
        batch_end = min(batch_start + batch_size, num_samples)
        batch_ids = token_ids_list[batch_start:batch_end]
        batch_labels_dummy = [0] * len(batch_ids)
        batch_prompts, _ = collate_fn(batch_ids, batch_labels_dummy)

        attention_mask = (batch_prompts != 0).half()
        batch_prompts = batch_prompts.to(device)
        attention_mask = attention_mask.to(device)

        with autocast(dtype=torch.float16):
            with torch.no_grad():
                outputs = model(
                    input_ids=batch_prompts.squeeze(1),
                    attention_mask=attention_mask.squeeze(1),
                    output_hidden_states=True,
                    return_dict=True,
                )
        last_layer_hidden_state = outputs.hidden_states[-1]
        last_token_rep = get_last_non_padded_token_rep(
            last_layer_hidden_state,
            attention_mask.squeeze(1)
        )
        for i in range(last_token_rep.shape[0]):
            features.append(last_token_rep[i].detach().cpu())

        torch.cuda.empty_cache()

    return features


for bench in bench_set:
    # Load train / val / test data
    train_path = os.path.join(DATA_ROOT, bench, llm, 'train.json')
    val_path = os.path.join(DATA_ROOT, bench, llm, 'val.json')
    test_path = os.path.join(DATA_ROOT, bench, llm, 'test.json')

    with open(train_path, 'r') as f:
        train_data = json.load(f)
    with open(val_path, 'r') as f:
        val_data = json.load(f)
    with open(test_path, 'r') as f:
        test_data = json.load(f)

    print(f'[{bench}] train: {len(train_data)}, val: {len(val_data)}, test: {len(test_data)}')

    # Merge all splits and track which split each sample belongs to
    all_data = []
    split_labels = []
    for d in train_data:
        all_data.append(d)
        split_labels.append('train')
    for d in val_data:
        all_data.append(d)
        split_labels.append('val')
    for d in test_data:
        all_data.append(d)
        split_labels.append('test')

    # Pre-tokenize R and E inputs
    ids = [d['id'] for d in all_data]
    R_label = [d['R-label'] for d in all_data]
    E_label = [d['E-label'] for d in all_data]
    R_token_ids = [tokenizer(d['prompt'] + d['llm_answer'])['input_ids'] for d in all_data]
    E_token_ids = [tokenizer(d['eval_prompt'] + d['eval_answer'])['input_ids'] for d in all_data]

    # R-TSV inference
    print(f'[{bench}] Running R-TSV inference...')
    load_and_swap_tsv('R', bench)
    R_features = run_inference(R_token_ids)

    # E-TSV inference
    print(f'[{bench}] Running E-TSV inference...')
    load_and_swap_tsv('E', bench)
    E_features = run_inference(E_token_ids)

    # Merge R/E features and group by split
    feat_train, feat_val, feat_test = [], [], []
    for i in range(len(all_data)):
        info = {
            'id': ids[i],
            'R-label': R_label[i],
            'E-label': E_label[i],
            'R-Tsv': R_features[i],   # (hidden_size,)
            'E-Tsv': E_features[i],   # (hidden_size,)
        }
        if split_labels[i] == 'train':
            feat_train.append(info)
        elif split_labels[i] == 'val':
            feat_val.append(info)
        else:
            feat_test.append(info)

    # Save to feature/tsv/{bench}/{llm}/tsv-RE.pt
    save_dir = os.path.join(SCRIPT_DIR, bench, llm)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'tsv-RE.pt')
    torch.save({'train': feat_train, 'val': feat_val, 'test': feat_test}, save_path)
    print(f'Saved: {save_path}  (train: {len(feat_train)}, val: {len(feat_val)}, test: {len(feat_test)})')
