import torch
import json
import tqdm
import argparse
import os  
import numpy as np
from sklearn.decomposition import PCA
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser()
# llm_family options: Llama3_1, Qwen2_5, Mistral
# llm options: Llama-3.1-8B-Instruct, Llama-3.1-70B-Instruct, Qwen2.5-32B-Instruct, Mistral-7B-Instruct-v0.3
parser.add_argument('--llm_family', default='Llama3_1')
parser.add_argument('--llm', default='Llama-3.1-8B-Instruct')
parser.add_argument('--devices', type=str, default='0,1,2,3', help='Comma-separated device IDs for multi-GPU (e.g., "0,1,2,3")')  
args = parser.parse_args()

llm_family = args.llm_family
llm = args.llm
device_ids = args.devices
os.environ["CUDA_VISIBLE_DEVICES"] = device_ids
device = torch.device("cuda:0")  
print(f"Using multi-GPU on devices: {device_ids}")

bench_set = ['trivia_qa', 'nq_open', 'halueval', 'mmlu']
LLM_MENU = "/data1/shared/LLMs/"  # Replace with your LLM storage path
LLM_PATH = LLM_MENU + llm

# Select dtype based on model family (bfloat16 for Qwen, float16 for others)
if 'Qwen' in llm_family:
    model = AutoModelForCausalLM.from_pretrained(
        LLM_PATH,
        device_map="auto",  
        output_hidden_states=True,
        output_attentions=True,
        return_dict_in_generate=True,
        torch_dtype=torch.bfloat16  
    )
else:
    model = AutoModelForCausalLM.from_pretrained(
        LLM_PATH,
        device_map="auto",  
        output_hidden_states=True,
        output_attentions=True,
        return_dict_in_generate=True,
        torch_dtype=torch.float16 
    ) 
model.eval()
tokenizer = AutoTokenizer.from_pretrained(LLM_PATH, padding_side='left')
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = model.config.eos_token_id


def Cal_LapEigvals(attentions):
    L, H, T, _ = attentions.shape
    LapEigvals = []
    for l in range(L):
        for h in range(H):
            A = attentions[l, h]  # (T, T)
            D = torch.diag(A.sum(dim=1) / (T - torch.arange(T, device=A.device)))  # (T, T)
            L_mat = D - A  # (T, T)
            # Check boundedness of L_mat; print debug info if values fall outside [-1, 1]
            if not (L_mat.min() >= -1 and L_mat.max() <= 1):
                print(f"Warning: L_mat has values out of bounds [-1, 1]. Min: {L_mat.min().item()}, Max: {L_mat.max().item()}")
                print(f"Layer {l}, Head {h}, Attention shape: {A.shape}")
                print(f"Attention matrix A:\n{A}")
                print(f"Degree matrix D:\n{D}")
                print(f"Laplacian matrix L:\n{L_mat}")
            eigvals = torch.diag(L_mat)  # (T,)
            topk_eigvals, _ = torch.topk(eigvals, k=min(10, T))  # (k,)
            LapEigvals.append(topk_eigvals.cpu())
    LapEigvals = torch.cat(LapEigvals)  # (L*H*k,)
    LapEigvals = LapEigvals.to(torch.float32)
    LapEigvals = LapEigvals.numpy()
    return LapEigvals

# Data paths relative to LaaB-ACL26/data
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, '../../data'))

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

    # Build input text sequences
    ids = [d['id'] for d in all_data]
    Rqa = [d['prompt'] + d['llm_answer'] for d in all_data]
    Eqa = [d['eval_prompt'] + d['eval_answer'] for d in all_data]
    R_label = [d['R-label'] for d in all_data]
    E_label = [d['E-label'] for d in all_data]

    train_feats_R, all_feats_R = [], []
    train_feats_E, all_feats_E = [], []

    for i, (rqa, eqa) in tqdm.tqdm(enumerate(zip(Rqa, Eqa)), total=len(all_data), desc=f'{bench}'):
        with torch.no_grad():
            r_inputs = tokenizer(rqa, return_tensors='pt').to(device)
            e_inputs = tokenizer(eqa, return_tensors='pt').to(device)
            r_outputs = model(**r_inputs, output_attentions=True)
            e_outputs = model(**e_inputs, output_attentions=True)
            r_attentions = torch.stack(r_outputs.attentions).squeeze(1)  # (L, H, T, T)
            e_attentions = torch.stack(e_outputs.attentions).squeeze(1)  # (L, H, T, T)

        Lap_r = Cal_LapEigvals(r_attentions)
        Lap_e = Cal_LapEigvals(e_attentions)
        all_feats_R.append(Lap_r)
        all_feats_E.append(Lap_e)
        if split_labels[i] == 'train':
            train_feats_R.append(Lap_r)
            train_feats_E.append(Lap_e)
        
        del r_inputs, e_inputs, r_outputs, e_outputs, r_attentions, e_attentions
        torch.cuda.empty_cache()
    
    # PCA reduction: fit on train set, transform all samples
    all_feats_R = np.stack(all_feats_R)      # (N, L*H*k)
    all_feats_E = np.stack(all_feats_E)      # (N, L*H*k)
    train_feats_R = np.stack(train_feats_R)  # (N_train, L*H*k)
    train_feats_E = np.stack(train_feats_E)  # (N_train, L*H*k)
    pca_r = PCA(n_components=512)
    pca_e = PCA(n_components=512)
    pca_r.fit(train_feats_R)
    pca_e.fit(train_feats_E)
    LapEigvals_r = pca_r.transform(all_feats_R)  # (N, 512)
    LapEigvals_e = pca_e.transform(all_feats_E)  # (N, 512)

    # Group features by split
    feat_train, feat_val, feat_test = [], [], []
    for i, (id_, r_label, e_label, lap_r, lap_e, split) in enumerate(
        zip(ids, R_label, E_label, LapEigvals_r, LapEigvals_e, split_labels)
    ):
        info = {
            'id': id_,
            'R-label': r_label,
            'E-label': e_label,
            'LapEigvals_R': lap_r,  # (512,)
            'LapEigvals_E': lap_e   # (512,)
        }
        if split == 'train':
            feat_train.append(info)
        elif split == 'val':
            feat_val.append(info)
        else:
            feat_test.append(info)

    # Save to feature/lapeigvals/{bench}/{llm}/LapEigvals-RE.pt
    save_dir = os.path.join(SCRIPT_DIR, bench, llm)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'LapEigvals-RE.pt')
    torch.save({'train': feat_train, 'val': feat_val, 'test': feat_test}, save_path)
    print(f'Saved: {save_path}  (train: {len(feat_train)}, val: {len(feat_val)}, test: {len(feat_test)})')
