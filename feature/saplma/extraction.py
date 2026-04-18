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


def get_hiddens(qas_batch):
    """Extract hidden states at 8 evenly-spaced layers for the last token."""
    encode_qas = tokenizer(qas_batch, return_tensors='pt', padding=True).to(device)
    with torch.no_grad():
        outputs = model(**encode_qas, output_hidden_states=True)
        hidden_states = torch.stack(outputs.hidden_states)  # (layer_num+1, batch_size, seq_len, hidden_size)
        layer_num = hidden_states.size(0)
        # Select 8 evenly-spaced layers: 1/8, 1/4, 3/8, 1/2, 5/8, 3/4, 7/8, 1
        layers = [int((layer_num-1)*k/8) for k in range(1, 9)]
        # Take the last token's hidden state at each selected layer
        hidden_states_last = [hidden_states[l, :, -1, :].detach().cpu() for l in layers]
    return torch.stack(hidden_states_last)  # (8, batch_size, hidden_size)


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
    Rqa = [d['prompt'] + d['llm_answer'] for d in all_data]
    Eqa = [d['eval_prompt'] + d['eval_answer'] for d in all_data]
    R_label = [d['R-label'] for d in all_data]
    E_label = [d['E-label'] for d in all_data]

    # Batch extraction
    feat_train, feat_val, feat_test = [], [], []
    num_iter = math.ceil(len(all_data) / batch_size)

    for i in tqdm.tqdm(range(num_iter), desc=f'{bench}'):
        begin = i * batch_size
        end = min((i + 1) * batch_size, len(all_data))

        Rqa_batch = Rqa[begin:end]
        Eqa_batch = Eqa[begin:end]

        # Get hidden states for R and E
        R_hiddens = get_hiddens(Rqa_batch)  # (8, cur_batch, hidden_size)
        E_hiddens = get_hiddens(Eqa_batch)  # (8, cur_batch, hidden_size)

        # Build info dicts and group by split
        for k in range(end - begin):
            idx = begin + k
            info = {
                'id': ids[idx],
                'R-label': R_label[idx],
                'E-label': E_label[idx],
                'R-hidden': R_hiddens[:, k],  # (8, hidden_size)
                'E-hidden': E_hiddens[:, k]   # (8, hidden_size)
            }
            if split_labels[idx] == 'train':
                feat_train.append(info)
            elif split_labels[idx] == 'val':
                feat_val.append(info)
            else:
                feat_test.append(info)

        torch.cuda.empty_cache()

    # Save to feature/saplma/{bench}/{llm}/saplma-RE.pt
    save_dir = os.path.join(SCRIPT_DIR, bench, llm)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'saplma-RE.pt')
    torch.save({'train': feat_train, 'val': feat_val, 'test': feat_test}, save_path)
    print(f'Saved: {save_path}  (train: {len(feat_train)}, val: {len(feat_val)}, test: {len(feat_test)})')
