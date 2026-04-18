import torch
import json
import tqdm
import math
import argparse
import os
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser()
# llm_family options: Llama3_1, Qwen2_5, Mistral
# llm options: Llama-3.1-8B-Instruct, Llama-3.1-70B-Instruct, Qwen2.5-32B-Instruct, Mistral-7B-Instruct-v0.3
parser.add_argument('--llm_family', default='Llama3_1')
parser.add_argument('--llm', default='Llama-3.1-8B-Instruct')
parser.add_argument('--devices', type=str, default='0,1,2,3', help='Comma-separated device IDs for multi-GPU (e.g., "0,1,2,3")')
parser.add_argument('--batch_size', type=int, default=8)
args = parser.parse_args()

llm_family = args.llm_family
llm = args.llm
device_ids = args.devices
batch_size = args.batch_size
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
        output_attentions=False,
        return_dict_in_generate=True,
        torch_dtype=torch.bfloat16
    )
else:
    model = AutoModelForCausalLM.from_pretrained(
        LLM_PATH,
        device_map="auto",
        output_hidden_states=True,
        output_attentions=False,
        return_dict_in_generate=True,
        torch_dtype=torch.float16
    )
model.eval()
tokenizer = AutoTokenizer.from_pretrained(LLM_PATH, padding_side='left')
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = model.config.eos_token_id

# Get model parameters for logit lens
RMS_Norm = model.language_model.norm if hasattr(model, "language_model") else model.model.norm
unembedding = model.lm_head
vocab = tokenizer.get_vocab()
layer_num = len(model.language_model.layers) if hasattr(model, "language_model") else len(model.model.layers)

# BOS offset per model family
bos_offset = {
    'Llama3_1': 1,
    'Qwen2_5': 0,
    'Mistral': 1
}

# Yes/No token IDs for E-logitlens
Yes_tks_list = [
    'ĠYes', 'Ġyes', 'ĠYES', 'Yes', 'yes', 'YES', '▁Yes', '▁yes', '▁YES', 'ĠY', 'Ġy', 'Y', 'y', '▁Y', '▁y',
    'ĠTrue', 'Ġtrue', 'ĠTRUE', 'True', 'true', 'TRUE', '▁True', '▁true', '▁TRUE',
    'ĠCorrect', 'Ġcorrect', 'ĠCORRECT', 'Correct', 'correct', 'CORRECT', '▁Correct', '▁correct', '▁CORRECT'
]
No_tks_list = [
    'ĠNo', 'Ġno', 'ĠNO', 'No', 'no', 'NO', '▁No', '▁no', '▁NO', 'ĠN', 'Ġn', 'N', 'n', '▁N', '▁n',
    'ĠFalse', 'Ġfalse', 'ĠFALSE', 'False', 'false', 'FALSE', '▁False', '▁false', '▁FALSE',
    'ĠIncorrect', 'Ġincorrect', 'ĠINCORRECT', 'Incorrect', 'incorrect', 'INCORRECT', '▁Incorrect', '▁incorrect', '▁INCORRECT'
]
Yes_tkids = [vocab[tk] for tk in Yes_tks_list if tk in vocab]
No_tkids = [vocab[tk] for tk in No_tks_list if tk in vocab]


def get_R_logitlens(qas_batch, answers_batch):
    """Extract R-logitlens: per-layer probabilities for answer tokens via logit lens."""
    cur_batch_size = len(qas_batch)
    encode_qas = tokenizer(qas_batch, return_tensors='pt', padding=True).to(device)
    tkid_qas = encode_qas['input_ids']  # (batch_size, seq_len)
    encode_answers = tokenizer(answers_batch, return_tensors='pt', padding=True).to(device)
    atmask_answers = encode_answers['attention_mask']
    answers_len = atmask_answers.sum(dim=1).detach().cpu()
    answers_len = [int(l) - bos_offset[llm_family] for l in answers_len]

    with torch.no_grad():
        outputs = model(**encode_qas, output_hidden_states=True, output_attentions=False, return_dict=True)
        hidden_states = torch.stack(outputs.hidden_states)  # (layer_num+1, batch_size, seq_len, hidden_size)

        logitlens_batch = []
        for j in range(cur_batch_size):
            a_len = answers_len[j]
            # Shift hidden states left by 1 to align with answer token probabilities
            hidden_states_j = hidden_states[:, j, -a_len-1:-1, :]  # (layer_num+1, a_len, hidden_size)
            # Last layer already has RMSNorm applied before unembedding; apply to early layers
            hidden_j_last_layer = hidden_states_j[-1:]   # (1, a_len, hidden_dim)
            hidden_j_early_layer = hidden_states_j[:-1]  # (num_layers, a_len, hidden_dim)
            hidden_j_early_layer_norm = RMS_Norm(hidden_j_early_layer)
            hidden_j_last_layer = hidden_j_last_layer.to(hidden_j_early_layer_norm.device)
            hidden_j_norm = torch.cat([hidden_j_early_layer_norm, hidden_j_last_layer], dim=0)
            logits_j_dist = unembedding(hidden_j_norm)  # (num_layers+1, a_len, vocab_size)
            logits_j_dist = logits_j_dist[1:]  # skip layer 0
            probs_j_dist = torch.nn.functional.softmax(logits_j_dist, dim=-1)
            # Gather probabilities for the actual answer tokens
            tkid_a_j = tkid_qas[j, -a_len:]
            probs_a_j = []
            for idx in range(a_len):
                tkid = tkid_a_j[idx]
                probs_a_j.append(probs_j_dist[:, idx, tkid])
            probs_a_j = torch.stack(probs_a_j)  # (a_len, num_layers)
            logitlens_batch.append(probs_a_j.detach().cpu())
    return logitlens_batch


def get_E_logitlens(Eqs_batch):
    """Extract E-logitlens: per-layer Yes/No probabilities for the last token."""
    encode_Eqs = tokenizer(Eqs_batch, return_tensors='pt', padding=True).to(device)
    with torch.no_grad():
        outputs = model(**encode_Eqs, output_hidden_states=True)
        hidden_states = torch.stack(outputs.hidden_states)  # (layer_num+1, batch_size, seq_len, hidden_size)

        hidden_lasttk = hidden_states[:, :, -1, :]  # (layer_num+1, batch_size, hidden_size)
        hidden_last_layer = hidden_lasttk[-1:]   # (1, batch_size, hidden_dim)
        hidden_early_layer = hidden_lasttk[:-1]  # (num_layers, batch_size, hidden_dim)
        hidden_early_layer_norm = RMS_Norm(hidden_early_layer)
        hidden_last_layer = hidden_last_layer.to(hidden_early_layer_norm.device)
        hidden_norm = torch.cat([hidden_early_layer_norm, hidden_last_layer], dim=0)
        hidden_norm = hidden_norm[1:]  # skip layer 0, shape: (num_layers, batch_size, hidden_dim)
        logits = unembedding(hidden_norm)  # (num_layers, batch_size, vocab_size)
        probs = torch.nn.functional.softmax(logits, dim=-1)
        probs_yes = probs[:, :, Yes_tkids].sum(-1)  # (num_layers, batch_size)
        probs_no = probs[:, :, No_tkids].sum(-1)    # (num_layers, batch_size)
        probs_yes = probs_yes.permute(1, 0).detach().cpu()  # (batch_size, num_layers)
        probs_no = probs_no.permute(1, 0).detach().cpu()    # (batch_size, num_layers)
    return probs_yes, probs_no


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

    # Build input sequences
    ids = [d['id'] for d in all_data]
    Rq = [d['prompt'] for d in all_data]
    Ra = [d['llm_answer'] for d in all_data]
    Rqa = [q + a for q, a in zip(Rq, Ra)]
    Eq = [d['eval_prompt'] for d in all_data]
    R_label = [d['R-label'] for d in all_data]
    E_label = [d['E-label'] for d in all_data]

    # Batch extraction
    feat_train, feat_val, feat_test = [], [], []
    num_iter = math.ceil(len(all_data) / batch_size)

    for i in tqdm.tqdm(range(num_iter), desc=f'{bench}'):
        begin = i * batch_size
        end = min((i + 1) * batch_size, len(all_data))

        Rqa_batch = Rqa[begin:end]
        Ra_batch = Ra[begin:end]
        Eq_batch = Eq[begin:end]

        # R-logitlens
        R_ll_batch = get_R_logitlens(Rqa_batch, Ra_batch)
        # E-logitlens
        E_probs_yes, E_probs_no = get_E_logitlens(Eq_batch)

        # Build info dicts and group by split
        for k in range(end - begin):
            idx = begin + k
            info = {
                'id': ids[idx],
                'R-label': R_label[idx],
                'E-label': E_label[idx],
                'R-prob': R_ll_batch[k],         # (answer_len, num_layers)
                'E-prob-yes': E_probs_yes[k],    # (num_layers,)
                'E-prob-no': E_probs_no[k]       # (num_layers,)
            }
            if split_labels[idx] == 'train':
                feat_train.append(info)
            elif split_labels[idx] == 'val':
                feat_val.append(info)
            else:
                feat_test.append(info)

        torch.cuda.empty_cache()

    # Save to feature/logits/{bench}/{llm}/logits-RE.pt
    save_dir = os.path.join(SCRIPT_DIR, bench, llm)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'logits-RE.pt')
    torch.save({'train': feat_train, 'val': feat_val, 'test': feat_test}, save_path)
    print(f'Saved: {save_path}  (train: {len(feat_train)}, val: {len(feat_val)}, test: {len(feat_test)})')
