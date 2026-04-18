import torch
import json
import tqdm
import argparse
import os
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

# Newline symbol per model family (used to segment prompts)
symbol = {
    'Llama3_1': 'Ċ',
    'Qwen2_5': 'Ċ',
    'Mistral': '<0x0A>',
}

# Select dtype based on model family (bfloat16 for Qwen, float16 for others)
if 'Qwen' in llm_family:
    model = AutoModelForCausalLM.from_pretrained(
        LLM_PATH,
        device_map="auto",
        output_hidden_states=False,
        output_attentions=True,
        return_dict_in_generate=True,
        torch_dtype=torch.bfloat16
    )
else:
    model = AutoModelForCausalLM.from_pretrained(
        LLM_PATH,
        device_map="auto",
        output_hidden_states=False,
        output_attentions=True,
        return_dict_in_generate=True,
        torch_dtype=torch.float16
    )
model.eval()
tokenizer = AutoTokenizer.from_pretrained(LLM_PATH, padding_side='left')
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = model.config.eos_token_id


def extract_R_attn(prompt, llm_answer):
    """Extract R-lookback: attention ratio of answer tokens to 4 segments.

    R segments: ['begin', 'q', 'instruct', 'a']
    - begin/q/instruct: answer-to-prompt attention, segmented by newlines
    - a: answer-to-answer self-attention (autoregressive)

    Returns: (4, layers, heads) attention ratio tensor
    """
    qa = prompt + llm_answer
    inputs_q = tokenizer(prompt, return_tensors='pt').to(device)
    inputs_qa = tokenizer(qa, return_tensors='pt').to(device)
    len_q = inputs_q.input_ids.shape[1]
    len_qa = inputs_qa.input_ids.shape[1]
    len_a = len_qa - len_q

    with torch.no_grad():
        outputs_qa = model(**inputs_qa, output_hidden_states=False, output_attentions=True, synced_gpus=False)
    attn_qa = torch.stack(outputs_qa['attentions']).detach().cpu()  # (L, 1, H, seq_qa, seq_qa)
    attn_a2qa = attn_qa[:, :, :, len_q-1:len_qa-1].squeeze(1)     # (L, H, seq_a, seq_qa)
    attn_a2q = attn_a2qa[:, :, :, :len_q]                          # (L, H, seq_a, seq_q)

    # Find newline positions in prompt tokens → 2 newlines → 3 segments + 'a'
    tokens_q = tokenizer.convert_ids_to_tokens(inputs_q.input_ids[0].detach().cpu())
    c = [ii+1 for ii, x in enumerate(tokens_q) if symbol[llm_family] in x]
    c = [c[0], c[-1]]
    c.insert(0, 0)
    c.append(len(tokens_q))

    # Compute attention to prompt segments: begin, q, instruct
    parts = []
    for j in range(3):
        parts.append(torch.mean(attn_a2q[:, :, :, c[j]:c[j+1]], dim=-1))  # (L, H, seq_a)

    # Compute answer self-attention: for each answer token k, mean attention to previously generated tokens
    attn_a2a = []
    for k in range(len_a):
        if k == 0:
            attn_a2a.append(torch.zeros_like(attn_a2q[:, :, 0, 0]))  # (L, H)
        else:
            attn_a2a.append(torch.mean(attn_a2qa[:, :, k, len_q:len_q+k], dim=-1))  # (L, H)
    parts.append(torch.stack(attn_a2a, dim=-1))  # (L, H, seq_a)

    # Post-process: normalize across 4 parts, mean over answer tokens → (4, L, H)
    attn_stacked = torch.stack(parts)                     # (4, L, H, seq_a)
    attn_sum = attn_stacked.sum(dim=0, keepdim=True)      # (1, L, H, seq_a)
    attn_ratio = attn_stacked / attn_sum                  # (4, L, H, seq_a)
    attn_ratio = torch.mean(attn_ratio, dim=-1)           # (4, L, H)
    return attn_ratio


def extract_E_attn(eval_prompt, eval_answer):
    """Extract E-lookback: attention ratio of answer tokens to 6 eval_prompt segments.

    E segments: ['begin', 'q', 'a', 'does', 'please', 'end']
    (eval_prompt has 5 newlines separating the 6 segments)

    Returns: (6, layers, heads) attention ratio tensor
    """
    qa = eval_prompt + eval_answer
    inputs_q = tokenizer(eval_prompt, return_tensors='pt').to(device)
    inputs_qa = tokenizer(qa, return_tensors='pt').to(device)
    len_q = inputs_q.input_ids.shape[1]
    len_qa = inputs_qa.input_ids.shape[1]

    with torch.no_grad():
        outputs_qa = model(**inputs_qa, output_hidden_states=False, output_attentions=True, synced_gpus=False)
    attn_qa = torch.stack(outputs_qa['attentions']).detach().cpu()  # (L, 1, H, seq_qa, seq_qa)
    attn_a2qa = attn_qa[:, :, :, len_q-1:len_qa-1].squeeze(1)     # (L, H, seq_a, seq_qa)
    attn_a2q = attn_a2qa[:, :, :, :len_q]                          # (L, H, seq_a, seq_q)

    # Find newline positions in eval_prompt tokens → 5 newlines → 6 segments
    tokens_q = tokenizer.convert_ids_to_tokens(inputs_q.input_ids[0].detach().cpu())
    c = [ii+1 for ii, x in enumerate(tokens_q) if symbol[llm_family] in x]
    c = [c[0], c[1], c[2], c[3], c[4]]
    c.insert(0, 0)
    c.append(len(tokens_q))

    # Compute attention to each of 6 prompt segments
    parts = []
    for j in range(6):
        parts.append(torch.mean(attn_a2q[:, :, :, c[j]:c[j+1]], dim=-1))  # (L, H, seq_a)

    # Post-process: normalize across 6 parts, mean over answer tokens → (6, L, H)
    attn_stacked = torch.stack(parts)                     # (6, L, H, seq_a)
    attn_sum = attn_stacked.sum(dim=0, keepdim=True)      # (1, L, H, seq_a)
    attn_ratio = attn_stacked / attn_sum                  # (6, L, H, seq_a)
    attn_ratio = torch.mean(attn_ratio, dim=-1)           # (6, L, H)
    return attn_ratio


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

    # Per-sample extraction (not batched — each sample has different token-level segmentation)
    feat_train, feat_val, feat_test = [], [], []

    for i, d in tqdm.tqdm(enumerate(all_data), total=len(all_data), desc=f'{bench}'):
        R_attn = extract_R_attn(d['prompt'], d['llm_answer'])
        E_attn = extract_E_attn(d['eval_prompt'], d['eval_answer'])

        info = {
            'id': d['id'],
            'R-label': d['R-label'],
            'E-label': d['E-label'],
            'R-attn': R_attn,  # (4, L, H)
            'E-attn': E_attn   # (6, L, H)
        }

        if split_labels[i] == 'train':
            feat_train.append(info)
        elif split_labels[i] == 'val':
            feat_val.append(info)
        else:
            feat_test.append(info)

        if i % 25 == 0:
            torch.cuda.empty_cache()

    # Save to feature/lookback/{bench}/{llm}/lookback-RE.pt
    save_dir = os.path.join(SCRIPT_DIR, bench, llm)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'lookback-RE.pt')
    torch.save({'train': feat_train, 'val': feat_val, 'test': feat_test}, save_path)
    print(f'Saved: {save_path}  (train: {len(feat_train)}, val: {len(feat_val)}, test: {len(feat_test)})')
