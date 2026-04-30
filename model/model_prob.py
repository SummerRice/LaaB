# Classifier architecture, compatible with Logits Lens baseline method
import torch
from torch import nn, optim
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import math
from .trainer import Trainer, Trainer_LaaB_S1, Trainer_LaaB_S2
from .loss_funcs import LaaB_S2_Loss, LaaB_S1_Loss

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim, dropout, output_layer=True):
        super().__init__()
        layers = list()
        for hidden_dim in hidden_dims:
            layers.append(torch.nn.Linear(input_dim, hidden_dim))
            # Activation + Dropout
            layers.append(torch.nn.ReLU())
            layers.append(torch.nn.Dropout(p=dropout))
            input_dim = hidden_dim
        if output_layer:
            layers.append(torch.nn.Linear(input_dim, output_dim))
            if output_dim == 1:
                layers.append(torch.nn.Sigmoid())
        self.mlp = torch.nn.Sequential(*layers)
    def forward(self, x):
        return self.mlp(x)


class Rprob_Det(nn.Module):
    def __init__(self, llm_layer_num, dropout):
        super().__init__()
        embed_size = llm_layer_num
        self.embed_size = embed_size
        self.encoder_layer = TransformerEncoderLayer(d_model=embed_size, nhead=4, 
                        dim_feedforward=embed_size*4,  dropout=dropout, batch_first=True)
        self.encoder = TransformerEncoder(self.encoder_layer, num_layers=2)
        self.LN = nn.LayerNorm(embed_size)
        self.mlp = MLP(embed_size, [64, 16], 2, dropout, True)
    def forward(self, rep, attn_mask):
        # rep: [batch_size, seq_len, embed_size]; attn_mask: [batch_size, seq_len], 0 for padding, 1 for valid tokens
        _, seq_len, _ = rep.shape
        # Positional encoding
        pos_encod = torch.zeros((seq_len, self.embed_size), device=rep.device)
        pos = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        i = torch.arange(0, self.embed_size, 2, dtype=torch.float)
        div_term = torch.exp(i * (-math.log(10000.0) / self.embed_size))
        pos_encod[:, 0::2] = torch.sin(pos * div_term)
        pos_encod[:, 1::2] = torch.cos(pos * div_term)
        # Transformer encoder
        rep = rep + pos_encod
        rep = self.LN(rep)
        rep = self.encoder(rep, src_key_padding_mask=~attn_mask.bool())  # [batch_size, seq_len, embed_size]
        # Mean pooling (only over non-padding tokens)
        mask = attn_mask.unsqueeze(-1).type_as(rep)  # [batch_size, seq_len, 1]
        masked_rep = rep * mask
        lengths = mask.sum(dim=1)  # [batch_size, 1]
        pooled_rep = masked_rep.sum(dim=1) / lengths.clamp(min=1e-6)  # [batch_size, embed_size]
        logits = self.mlp(pooled_rep)  # [batch_size, 2]
        return logits


class Eprob_Det(nn.Module):
    def __init__(self, llm_layer_num, dropout):
        super().__init__()
        embed_size = llm_layer_num * 2
        self.mlp = MLP(embed_size, [128, 64, 16], 2, dropout, True)
    def forward(self, rep):
        # rep: [batch_size, llm_layer_num*2]
        logits = self.mlp(rep)  # [batch_size, 2]
        return logits


class Prob_Trainer(Trainer):
    def __init__(self, device, train_loader, val_loader, epoch, lr, 
                 llm_layer_num, dropout,
                 lw, role, 
                 model_path, log_path, tb_path):
        super().__init__(device, train_loader, val_loader, epoch, lr, model_path, log_path, tb_path)
        model_map = {'R': Rprob_Det, 'E': Eprob_Det}
        self.device = device
        self.role = role
        self.model = model_map[role](llm_layer_num, dropout).to(device)
        self.criterion = nn.CrossEntropyLoss(weight=lw.to(device))
        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=1e-5
        ) 
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    def get_loss(self, batch):
        role = self.role
        rep, label = self.to_device32(batch[f'rep_{role}'], batch[f'label_{role}'])
        if role == 'R':
            attn_mask = batch['mask_R'].to(self.device)
            logits = self.model(rep, attn_mask)
        else:
            logits = self.model(rep)
        ce_loss = self.criterion(logits, label)
        return ce_loss
    
    def get_output(self, batch):
        rep = batch[f'rep_{self.role}']
        rep = rep.to(torch.float32).to(self.device)
        if self.role == 'R':
            attn_mask = batch['mask_R'].to(self.device)
            logits = self.model(rep, attn_mask)
        else:
            logits = self.model(rep)
        return logits   


class Prob_Trainer_LaaB_S1(Trainer_LaaB_S1):
    def __init__(self, device, train_loader, val_loader, epoch, lr, 
                 llm_layer_num, dropout,
                 lw_R, lw_E,
                 model_path, log_path, tb_path):
        super().__init__(device, train_loader, val_loader, epoch, lr, model_path, log_path, tb_path)
        self.device = device
        self.model_R = Rprob_Det(llm_layer_num, dropout).to(device)
        self.model_E = Eprob_Det(llm_layer_num, dropout).to(device)
        self.criterion = LaaB_S1_Loss(device, lw_R, lw_E, delta=0.5)  
        self.optimizer_R = optim.AdamW(
            self.model_R.parameters(), lr=lr[0], weight_decay=1e-5
        ) 
        self.optimizer_E = optim.AdamW(
            self.model_E.parameters(), lr=lr[1], weight_decay=1e-5
        )
        self.scheduler_R = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer_R, mode='min', factor=0.5, patience=5, verbose=True)
        self.scheduler_E = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer_E, mode='min', factor=0.5, patience=5, verbose=True)

    def get_loss(self, batch, role='R'):
        rep_R, rep_E, attn_mask_R, label_R, label_E = self.to_device32(batch['rep_R'], batch['rep_E'], batch['mask_R'], batch['label_R'], batch['label_E'])
        if role == 'R':
            logits_R = self.model_R(rep_R, attn_mask_R)
            with torch.no_grad(): logits_E = self.model_E(rep_E)
        else:
            logits_E = self.model_E(rep_E)
            with torch.no_grad(): logits_R = self.model_R(rep_R, attn_mask_R)
        ce_loss, logic_loss = self.criterion(logits_R, logits_E, label_R, label_E, role=role)
        return {
            'total': None,
            'BCE': ce_loss,
            'logic': logic_loss,
        }

    def get_output(self, batch, role='R'):
        rep = batch['rep_R'] if role == 'R' else batch['rep_E']
        rep = rep.to(torch.float32).to(self.device)
        if role == 'R':
            attn_mask = batch['mask_R'].to(self.device)
            logits = self.model_R(rep, attn_mask)
        else:
            logits = self.model_E(rep)
        return logits
    

class Prob_Trainer_LaaB_S2(Trainer_LaaB_S2):
    def __init__(self, device, train_loader, val_loader, epoch, lr, 
                 llm_layer_num, dropout,
                 lw_R, lw_E, lw_RE, 
                 model_path, log_path, tb_path):
        super().__init__(device, train_loader, val_loader, epoch, lr, model_path, log_path, tb_path)
        self.device = device
        self.model_R = Rprob_Det(llm_layer_num, dropout).to(device)
        self.model_E = Eprob_Det(llm_layer_num, dropout).to(device)
        self.criterion = LaaB_S2_Loss(device, lw_R, lw_E, lw_RE, delta=0.5)
        self.optimizer = optim.AdamW(
            list(self.model_R.parameters()) + list(self.model_E.parameters()), 
            lr=lr, weight_decay=1e-5
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=5, verbose=True)
    
    def get_loss(self, batch):
        rep_R, rep_E, attn_mask_R, label_R, label_E = self.to_device32(batch['rep_R'], batch['rep_E'], batch['mask_R'], batch['label_R'], batch['label_E'])
        logits_R = self.model_R(rep_R, attn_mask_R)
        logits_E = self.model_E(rep_E)
        ce_loss_R, ce_loss_E, logic_loss = self.criterion(logits_R, logits_E, label_R, label_E)
        return {
            'total': None,
            'BCE_R': ce_loss_R,
            'BCE_E': ce_loss_E,
            'logic': logic_loss
        }

    def get_output(self, batch, role='R'):
        rep = batch['rep_R'] if role == 'R' else batch['rep_E']
        rep = rep.to(torch.float32).to(self.device)
        if role == 'R':
            attn_mask = batch['mask_R'].to(self.device)
            logits = self.model_R(rep, attn_mask)
        else:
            logits = self.model_E(rep)
        return logits


class DictDataset_Prob(torch.utils.data.Dataset):
    def __init__(self, R_probs, E_probs, R_masks, R_labels, E_labels):
        self.data = {
            "rep_R": R_probs,
            "rep_E": E_probs,
            "mask_R": R_masks,
            "label_R": R_labels,
            "label_E": E_labels,
        }
    def __len__(self):
        return len(self.data["rep_R"])
    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.data.items()}