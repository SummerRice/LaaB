import torch
import torch.nn as nn
import torch.nn.functional as F

# huber loss for logic constraints
class LogicLoss_Noreduce(nn.Module):
    def __init__(self, delta=0.5):
        super().__init__()
        self.delta = delta
    def forward(self, score_R, score_E, label_R, label_E):
        agree_mask = (label_R == label_E).float()
        disagree_mask = 1 - agree_mask
        align_input = score_R - score_E
        complement_input = score_E + score_R - 1.0
        align_target = torch.zeros_like(score_R)
        complement_target = torch.zeros_like(score_R)
        align_loss = F.huber_loss(align_input, align_target, delta=self.delta, reduction='none')
        complement_loss = F.huber_loss(complement_input, complement_target, delta=self.delta, reduction='none')
        logic_loss = agree_mask * align_loss + disagree_mask * complement_loss    # [batch_size]
        return logic_loss


class LaaB_S1_Loss(nn.Module):
    def __init__(self, device, lw_R, lw_E, delta=0.5):
        super().__init__()
        self.device = device
        self.lw_R = lw_R.to(device)
        self.lw_E = lw_E.to(device)
        self.criterion_R = nn.CrossEntropyLoss(weight=self.lw_R)
        self.criterion_E = nn.CrossEntropyLoss(weight=self.lw_E)
        self.logic_loss_func = LogicLoss_Noreduce(delta)

    def forward(self, logits_R, logits_E, label_R, label_E, role='R'):
        ce_loss = self.criterion_R(logits_R, label_R) if role == 'R' else self.criterion_E(logits_E, label_E)
        score_R, score_E = F.softmax(logits_R, dim=1), F.softmax(logits_E, dim=1)
        logic_loss = self.logic_loss_func(score_R[:, 1], score_E[:, 1], label_R, label_E)
        idx = torch.arange(score_R.size(0), device=score_R.device)
        p_R, p_E = score_R[idx, label_R], score_E[idx, label_E]
        eps = 1e-4
        p_R = torch.clamp(p_R, min=eps)
        p_E = torch.clamp(p_E, min=eps)
        # Confidence-based logic weight: log(1 + p_peer / p_self)
        if role == 'R':
            conf = torch.log1p(p_E / p_R)
        else:
            conf = torch.log1p(p_R / p_E)
        # conf should not participate in backpropagation
        conf = conf.detach()
        Logic_Loss = (conf * logic_loss).mean()
        return ce_loss, Logic_Loss
    

class LaaB_S2_Loss(nn.Module):
    def __init__(self, device, lw_R, lw_E, lw_RE, delta=0.5):
        super().__init__()
        self.device = device
        self.lw_R = lw_R.to(device)
        self.lw_E = lw_E.to(device)
        self.lw_RE = lw_RE.to(device)
        self.criterion_R = nn.CrossEntropyLoss(weight=self.lw_R)
        self.criterion_E = nn.CrossEntropyLoss(weight=self.lw_E)
        self.logic_loss_func = LogicLoss_Noreduce(delta)
    def forward(self, logits_R, logits_E, label_R, label_E):
        ce_loss_R = self.criterion_R(logits_R, label_R)
        ce_loss_E = self.criterion_E(logits_E, label_E)
        logic_loss = self.logic_loss_func(
            F.softmax(logits_R, dim=1)[:, 1], 
            F.softmax(logits_E, dim=1)[:, 1], 
            label_R, label_E
        )
        # weighted logic loss (lw_RE)
        Logic_Loss = (self.lw_RE[2*label_R+label_E] * logic_loss).mean()
        return ce_loss_R, ce_loss_E, Logic_Loss