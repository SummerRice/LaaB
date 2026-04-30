# Classifier architecture, compatible with SAPLMA / LapEigvals / TSV baseline methods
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


class Hidden_Det(nn.Module):
    def __init__(self, llm_dim, mlp_hidden_dims, dropout):
        super().__init__()
        self.mlp = MLP(llm_dim, mlp_hidden_dims, 2, dropout, True)
    def forward(self, rep):
        # rep: [batch_size, llm_dim]
        logits = self.mlp(rep)
        return logits


class Hidden_Trainer(Trainer):
    def __init__(self, device, train_loader, val_loader, epoch, lr, 
                 llm_dim, mlp_hidden_dims, dropout,
                 lw, role, 
                 model_path, log_path, tb_path):
        super().__init__(device, train_loader, val_loader, epoch, lr, model_path, log_path, tb_path)
        self.device = device
        self.role = role
        self.model = Hidden_Det(llm_dim, mlp_hidden_dims, dropout).to(device)
        self.criterion = nn.CrossEntropyLoss(weight=lw.to(device))
        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=1e-5
        ) 
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    def get_loss(self, batch):
        role = self.role
        rep, label = self.to_device32(batch[f'rep_{role}'], batch[f'label_{role}'])
        logits = self.model(rep)
        ce_loss = self.criterion(logits, label)
        return ce_loss
    
    def get_output(self, batch):
        rep = batch[f'rep_{self.role}']
        rep = rep.to(torch.float32).to(self.device)
        logits = self.model(rep)
        return logits


class Hidden_Trainer_LaaB_S1(Trainer_LaaB_S1):
    def __init__(self, device, train_loader, val_loader, epoch, lr, 
                 llm_dim, mlp_hidden_dims, mlp_dropout,
                 lw_R, lw_E,
                 model_path, log_path, tb_path):
        super().__init__(device, train_loader, val_loader, epoch, lr, model_path, log_path, tb_path)
        self.device = device
        self.model_R = Hidden_Det(llm_dim, mlp_hidden_dims, mlp_dropout).to(device)
        self.model_E = Hidden_Det(llm_dim, mlp_hidden_dims, mlp_dropout).to(device)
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
        rep_R, rep_E, label_R, label_E = self.to_device32(batch['rep_R'], batch['rep_E'], batch['label_R'], batch['label_E'])
        if role == 'R':
            logits_R = self.model_R(rep_R)
            with torch.no_grad(): logits_E = self.model_E(rep_E)
        else:
            logits_E = self.model_E(rep_E)
            with torch.no_grad(): logits_R = self.model_R(rep_R)
        ce_loss, logic_loss = self.criterion(logits_R, logits_E, label_R, label_E, role=role)
        return {
            'total': None,
            'BCE': ce_loss,
            'logic': logic_loss,
        }
    
    def get_output(self, batch, role='R'):
        rep = batch['rep_R'] if role == 'R' else batch['rep_E']
        rep = rep.to(torch.float32).to(self.device)
        logits = self.model_R(rep) if role == 'R' else self.model_E(rep)
        return logits


class Hidden_Trainer_LaaB_S2(Trainer_LaaB_S2):
    def __init__(self, device, train_loader, val_loader, epoch, lr, 
                 llm_dim, mlp_hidden_dims, mlp_dropout,
                 lw_R, lw_E, lw_RE, 
                 model_path, log_path, tb_path):
        super().__init__(device, train_loader, val_loader, epoch, lr, model_path, log_path, tb_path)
        self.device = device
        self.model_R = Hidden_Det(llm_dim, mlp_hidden_dims, mlp_dropout).to(device)
        self.model_E = Hidden_Det(llm_dim, mlp_hidden_dims, mlp_dropout).to(device)
        self.criterion = LaaB_S2_Loss(device, lw_R, lw_E, lw_RE, delta=0.5)
        self.optimizer = optim.AdamW(
            list(self.model_R.parameters()) + list(self.model_E.parameters()), 
            lr=lr, weight_decay=1e-5
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    def get_loss(self, batch):
        rep_R, rep_E, label_R, label_E = self.to_device32(batch['rep_R'], batch['rep_E'], batch['label_R'], batch['label_E'])
        logits_R = self.model_R(rep_R)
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
        logits = self.model_R(rep) if role == 'R' else self.model_E(rep)
        return logits


class DictDataset_Hidden(torch.utils.data.Dataset):
    def __init__(self, R_hiddens, E_hiddens, R_labels, E_labels):
        self.data = {
            "rep_R": R_hiddens,
            "rep_E": E_hiddens,
            "label_R": R_labels,
            "label_E": E_labels,
        }
    def __len__(self):
        return len(self.data["rep_R"])
    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.data.items()}