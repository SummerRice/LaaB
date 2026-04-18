"""TSV_Train.py — Train Truth-Separating Vectors (TSV) on a frozen LLM.

This script learns a per-layer steering vector (TSV) that is injected into the
residual stream of a pre-trained LLM at a specified layer. Training uses an
Optimal-Transport loss with cosine similarity and EMA centroid updates to
separate truthful (label=1) from hallucinated (label=0) representations.

Workflow:
  1. Load a frozen LLM and create learnable TSV parameters.
  2. Inject TSV into the model via LlamaDecoderLayerWrapper.
  3. Train with OT loss + class-weight balancing; evaluate on val/test each epoch.
  4. Early stopping on val Macro-F1; save the best TSV parameters to disk.

The saved TSV parameters are consumed by TSV_Infer.py to extract TSV features.
"""
import os
import random
import json
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
import argparse
from train_utils import get_last_non_padded_token_rep, update_centroids_ema_hard, collate_fn
from transformers import AutoTokenizer, AutoModelForCausalLM
from llm_layers import add_tsv_layers
# Use accuracy and f1_score as evaluation metrics
from sklearn.metrics import accuracy_score, f1_score
from torch.cuda.amp import autocast, GradScaler
import torch.nn.functional as F
import logging

def seed_everything(seed: int):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

# Support class imbalance handling via class_weights in loss computation
def compute_ot_loss_cos(last_token_rep, centroids, pseudo_label, batch_size, args, class_weights=None):
    last_token_rep = F.normalize(last_token_rep, p=2, dim=-1)
    centroids = F.normalize(centroids, p=2, dim=-1)
    
    similarities = torch.matmul(last_token_rep, centroids.T)  
    similarities = similarities / args.cos_temp
    
    pt = F.softmax(similarities, dim=-1)  
    
    pseudo_label = pseudo_label.float()
    
    # Apply class weights to one-hot labels
    if class_weights is not None:
        weight_tensor = class_weights.to(pseudo_label.device).float()
        # Weight the one-hot labels by class weights
        pseudo_label = pseudo_label * weight_tensor

    ot_loss = -torch.sum(pseudo_label * torch.log(pt + 1e-8)) / pseudo_label.shape[0]
    return ot_loss, similarities

# Unified evaluation function (supports both val and test sets)
def eval_model(model, centroids, eval_prompts, eval_labels, device, batch_size, layer_number):
    model.eval() 
    all_predictions = []
    all_labels_combined = []
    num_samples = len(eval_prompts)
    
    with torch.no_grad():
        with autocast(dtype=torch.float16):
            for batch_start in range(0, num_samples, batch_size):
                batch_prompts = eval_prompts[batch_start:batch_start + batch_size]
                batch_labels = eval_labels[batch_start:batch_start + batch_size]
                batch_prompts, batch_labels = collate_fn(batch_prompts, batch_labels)
                
                attention_mask = (batch_prompts != 0).half().to(device)
                batch_prompts = batch_prompts.to(device)
                batch_labels = batch_labels.to(device)
                
                # Forward pass
                batch_prompts = batch_prompts.squeeze(1)
                attention_mask = attention_mask.squeeze(1)
                output = model(batch_prompts, attention_mask=attention_mask, output_hidden_states=True)
                last_layer_hidden_state = output.hidden_states[layer_number]
                last_token_rep = get_last_non_padded_token_rep(last_layer_hidden_state, attention_mask)
                
                last_token_rep = F.normalize(last_token_rep, p=2, dim=-1)
                curr_centroids = F.normalize(centroids, p=2, dim=-1)
                
                similarities = torch.matmul(last_token_rep, curr_centroids.T)  # Shape: [batch_size, 2]
                similarity_scores = torch.softmax(similarities / 0.1, dim=-1)
                
                # Use argmax to obtain discrete predictions (0/1)
                preds = torch.argmax(similarity_scores, dim=-1) 
                
                all_predictions.append(preds.cpu())
                all_labels_combined.append(batch_labels.cpu())
      
    all_predictions = torch.cat(all_predictions).numpy()
    all_labels_combined = torch.cat(all_labels_combined).numpy()
    
    # Compute Accuracy and Macro-F1
    acc = accuracy_score(all_labels_combined, all_predictions)
    macro_f1 = f1_score(all_labels_combined, all_predictions, average='macro')
    
    return acc, macro_f1

def train_model(model, tsv, optimizer, device, prompts, labels, args, class_weights):
    layer_number = -1
    
    # Logging directory setup
    log_dir = f"./logs-{args.role}/{args.llm}/{args.bench}/lr{args.lr}_layer{args.str_layer}_lam{args.lam}"
    log_file = os.path.join(log_dir, f"log.txt")
    os.makedirs(log_dir, exist_ok=True)
    
    # Model checkpoint directory setup
    save_dir = f"./saved_models-{args.role}/{args.llm}/{args.bench}"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"tsv_layer{args.str_layer}_lam{args.lam}_lr{args.lr}.pt")

    logging.basicConfig(filename=log_file, filemode="w", level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logging.info("Starting training")
    logging.info(f"Training parameters: component={args.component}, str_layer={args.str_layer}, class_weights={class_weights.tolist()}")
    
    train_prompts, val_prompts, test_prompts = prompts['train'], prompts['val'], prompts['test']
    train_labels, val_labels, test_labels = labels['train'], labels['val'], labels['test']
    batch_size = args.batch_size
    train_num = len(train_prompts)
    
    scaler = GradScaler()
    # Initialize Centroids
    centroids = torch.randn((2, model.config.hidden_size)).half().to(device)
    centroids = F.normalize(centroids, p=2, dim=1)   
    
    num_epochs = args.num_epochs  
    
    # Early stopping variables
    best_val_f1 = -1
    best_test_acc = -1
    best_test_f1 = -1
    best_epoch = -1
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train() # Ensure model is in training mode
        running_loss = 0.0
        total = 0
        
        # Process data in batches
        for batch_start in tqdm(range(0, train_num, batch_size), desc=f"Epoch {epoch+1}/{num_epochs} Batches", leave=False):
            batch_prompts = train_prompts[batch_start: batch_start + batch_size]
            batch_labels = train_labels[batch_start: batch_start + batch_size]
            batch_prompts, batch_labels = collate_fn(batch_prompts, batch_labels)            
            
            # Create attention masks
            attention_mask = (batch_prompts != 0).half()
            batch_prompts = batch_prompts.to(device)
            batch_labels = batch_labels.to(device)
            attention_mask = attention_mask.to(batch_prompts.device)

            # Forward pass
            with autocast(dtype=torch.float16):
                batch_prompts = batch_prompts.squeeze(1)
                attention_mask = attention_mask.squeeze(1)
                output = model(batch_prompts, attention_mask=attention_mask, output_hidden_states=True)
                last_layer_hidden_state = output.hidden_states[layer_number]
                
                last_token_rep = get_last_non_padded_token_rep(last_layer_hidden_state, attention_mask)
                
                # Force num_classes=2 to prevent one-hot dimension issues when batch has all 0s or all 1s
                batch_labels_oh = torch.nn.functional.one_hot(batch_labels, num_classes=2)
                
                # Pass class weights to loss computation
                ot_loss, similarities = compute_ot_loss_cos(last_token_rep, centroids, batch_labels_oh, batch_size, args, class_weights)
                loss = ot_loss 
                
                total += batch_labels.size(0)
                with torch.no_grad():
                     centroids = update_centroids_ema_hard(centroids, last_token_rep, batch_labels_oh, args)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            running_loss += loss.item() * batch_labels.size(0) 
            
        epoch_loss = running_loss / total  
        
        # Evaluate on validation and test sets
        val_acc, val_f1 = eval_model(model, centroids, val_prompts, val_labels, device, batch_size, layer_number)
        test_acc, test_f1 = eval_model(model, centroids, test_prompts, test_labels, device, batch_size, layer_number)

        # Log detailed metrics
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}, Test Acc: {test_acc:.4f}, Test F1: {test_f1:.4f}")
        logging.info(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {epoch_loss:.4f}, Val Acc: {val_acc:.4f}, Val Macro-F1: {val_f1:.4f}, Test Acc: {test_acc:.4f}, Test Macro-F1: {test_f1:.4f}")

        # Check early stopping and save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_test_acc = test_acc
            best_test_f1 = test_f1
            patience_counter = 0
            
            # Save best TSV parameters
            torch.save(tsv.state_dict(), save_path)
            
            print(f"--> New best Val Macro-F1: {best_val_f1:.4f}. Model parameters saved to {save_path}")
            logging.info(f"--> New best Val Macro-F1: {best_val_f1:.4f}. Model parameters saved to {save_path}")
        else:
            patience_counter += 1
            
        if patience_counter >= 3:
            print(f"Early stopping triggered at epoch {epoch+1}. No improvement in Val Macro-F1 for 3 consecutive epochs.")
            logging.info(f"Early stopping triggered at epoch {epoch+1}.")
            break

    # Output best test Acc and Macro-F1 after training completes
    print(f"\n================ Training Completed ================")
    print(f"Best Val Macro-F1 was {best_val_f1:.4f} at epoch {best_epoch+1}.")
    print(f"Final Output - Test Acc: {best_test_acc:.4f}, Test Macro-F1: {best_test_f1:.4f}")
    
    logging.info(f"================ Training Completed ================")
    logging.info(f"Best Val Macro-F1 was {best_val_f1:.4f} at epoch {best_epoch+1}.")
    logging.info(f"Final Output - Test Acc: {best_test_acc:.4f}, Test Macro-F1: {best_test_f1:.4f}")

    return best_val_f1

def main(): 
    parser = argparse.ArgumentParser()
    parser.add_argument('--llm_family', default='Llama3_1')
    parser.add_argument('--llm', default='Llama-3.1-8B-Instruct')
    parser.add_argument('--model_name', default='llama3.1-8B')
    parser.add_argument('--bench', type=str, default='trivia_qa')
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='Comma-separated device IDs for multi-GPU (e.g., "0,1,2,3")') 
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--cos_temp", type=float, default=0.1)
    parser.add_argument("--ema_decay", type=float, default=0.9)
    parser.add_argument("--lr", type=float, default=0.005)
    # str_layer: 8 for Llama-3.1-8B, 16 for Qwen2.5-32B/Mistral-7B, 40 for Llama-3.1-70B
    parser.add_argument("--str_layer", type=int, default=8)
    parser.add_argument("--component", type=str, default='res')
    parser.add_argument("--lam", type=float, default=5)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--optimizer", type=str, default='AdamW')
    parser.add_argument("--role", type=str, default='R')
    args = parser.parse_args()

    llm_family = args.llm_family
    llm = args.llm
    device_ids = args.devices
    os.environ["CUDA_VISIBLE_DEVICES"] = device_ids
    device = torch.device("cuda:0")
    print(f"Using multi-GPU on devices: {device_ids}")

    LLM_MENU = "/data1/shared/LLMs/"
    LLM_PATH = LLM_MENU + llm
    if 'Qwen' in llm_family:
        model = AutoModelForCausalLM.from_pretrained(LLM_PATH, low_cpu_mem_usage=True, torch_dtype=torch.bfloat16, device_map="auto", token = '')
    else:
        model = AutoModelForCausalLM.from_pretrained(LLM_PATH, low_cpu_mem_usage=True, torch_dtype=torch.float16, device_map="auto", token = '')
    tokenizer = AutoTokenizer.from_pretrained(LLM_PATH, token = '')
    
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, '../../data'))
    data_menu = os.path.join(DATA_ROOT, args.bench, llm)
    train_data = json.load(open(os.path.join(data_menu, 'train.json'), 'r'))
    val_data = json.load(open(os.path.join(data_menu, 'val.json'), 'r'))
    test_data = json.load(open(os.path.join(data_menu, 'test.json'), 'r'))
    
    # Randomly sample 2000 from train_data if it exceeds 2000
    if len(train_data) > 2000:
        train_data = random.sample(train_data, 2000)
    print(f"Train data size: {len(train_data)}, Val data size: {len(val_data)}, Test data size: {len(test_data)}")
    Data = {'train': train_data, 'val': val_data, 'test': test_data}
    Prompts, Labels = {}, {}
    
    if args.role == 'R':
        for split in ['train', 'val', 'test']:
            subset = Data[split]
            prompts = [tokenizer(d['prompt']+d['llm_answer'])['input_ids'] for d in subset]
            labels = [d['R-label'] for d in subset]
            Prompts[split] = prompts
            Labels[split] = np.asarray(labels)
    else:
        for split in ['train', 'val', 'test']:
            subset = Data[split]
            prompts = [tokenizer(d['eval_prompt']+d['eval_answer'])['input_ids'] for d in subset]
            labels = [d['E-label'] for d in subset]
            Prompts[split] = prompts
            Labels[split] = np.asarray(labels)

    # Compute class weights for imbalance handling (inversely proportional to class frequency)
    train_labels_np = Labels['train']
    count_0 = np.sum(train_labels_np == 0)
    count_1 = np.sum(train_labels_np == 1)
    total_samples = len(train_labels_np)
    
    weight_0 = total_samples / (2.0 * count_0) if count_0 > 0 else 1.0
    weight_1 = total_samples / (2.0 * count_1) if count_1 > 0 else 1.0
    class_weights = torch.tensor([weight_0, weight_1], dtype=torch.float16).to(device)
    print(f"Calculated Class Weights: Label 0 -> {weight_0:.4f}, Label 1 -> {weight_1:.4f}")
   
    num_layers = model.config.num_hidden_layers
    hidden_size = model.config.hidden_size     
    for param in model.parameters():
        param.requires_grad = False
        
    tsv = nn.ParameterList([nn.Parameter(torch.zeros(hidden_size), requires_grad=True) for _ in range(num_layers)])
    tsv.to(device)
        
    add_tsv_layers(model, tsv, [args.lam], args)
    
    optimizer = torch.optim.AdamW(list(tsv.parameters()), lr=args.lr)
    
    # Pass tsv (for parameter saving) and class_weights (for imbalance handling)
    train_model(model, tsv, optimizer, device, Prompts, Labels, args=args, class_weights=class_weights)

if __name__ == '__main__':
    seed_everything(43)
    main()
