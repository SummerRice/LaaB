import copy
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from .utils import Averager, metrics, metrics_table, loss_writer_laab_s1
from tabulate import tabulate

class Trainer:
    def __init__(self, device, train_loader, val_loader, epoch, lr, model_save_path, log_save_path, tb_save_path):
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epoch = epoch
        self.lr = lr
        self.model_save_path = model_save_path
        self.log_save_path = log_save_path
        self.writer = SummaryWriter(log_dir=tb_save_path)  # tensorboard log path

    def get_loss(self, batch):
        # Need to be implemented in derived class
        return None

    def get_output(self, batch):
        # Need to be implemented in derived class
        return None

    def to_device32(self, *args, dtype=torch.float32):
        return [x.to(dtype).to(self.device) if x.dtype.is_floating_point else x.to(self.device) for x in args] 

    def format_metrics_table(self, results, epoch_id=None, avg_loss=None, n_classes=2):
        tabel = metrics_table(results, epoch_id, avg_loss, n_classes)
        return tabel
    
    def show_metrics(self, results, epoch_id, avg_loss, test=False):
        log_text = self.format_metrics_table(
            results,
            epoch_id = None if test else epoch_id,
            avg_loss = None if test else avg_loss,
            n_classes = 2
        )
        print(log_text)

    def Training_log(self, results, epoch_id, avg_loss, test=False):
        log_text = self.format_metrics_table(
            results,
            epoch_id = None if test else epoch_id,
            avg_loss = None if test else avg_loss,
            n_classes = 2
        )
        if not test:
            with open(self.log_save_path, 'a') as f:
               f.write(log_text + "\n\n" + "#" * 50 + "\n\n")
        else:
            with open(self.log_save_path, 'a') as f:
                f.write("Test Results:\n")
                f.write(log_text + "\n\n" + "#" * 50 + "\n\n")
    
    def train(self, patience=10):
        min_loss = float('inf')
        best_result, best_state_dict = None, None
        best_epoch, wait = 0, 0
        for epoch_id in range(self.epoch):
            print('----epoch %d----' % (epoch_id+1))
            self.model.train()
            train_avg_loss = Averager()
            for batch in tqdm(self.train_loader):
                self.optimizer.zero_grad()
                loss = self.get_loss(batch)
                loss.backward()
                self.optimizer.step()
                train_avg_loss.add(loss.item())
            val_loss = self.valid_loss(self.val_loader)
            val_results = self.test(self.val_loader) 
            self.show_metrics(val_results, epoch_id, train_avg_loss, test=False)
            self.Training_log(val_results, epoch_id, train_avg_loss, test=False)
            self.scheduler.step(val_loss)
            # Check if this is the best model
            if val_loss < min_loss:
                min_loss = val_loss
                best_result = copy.deepcopy(val_results)
                best_state_dict = copy.deepcopy(self.model.state_dict())
                best_epoch = epoch_id
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"Early stopping triggered at epoch {epoch_id+1}. Best epoch: {best_epoch+1}")
                    break
        # Save the best model
        torch.save(best_state_dict, self.model_save_path)
        print('----best results----')
        self.show_metrics(best_result, best_epoch, train_avg_loss)
        return best_epoch

    def valid_loss(self, val_loader):
        self.model.eval()
        val_avg_loss = Averager()
        with torch.no_grad():
            for batch in tqdm(val_loader):
                loss = self.get_loss(batch)
                val_avg_loss.add(loss.item())
        return val_avg_loss.get()
    
    def test(self, dataloader, need_score=False):
        self.model.eval()
        y_true = torch.empty(0)
        y_score = torch.empty((0, 2))
        with torch.no_grad():
            for batch in tqdm(dataloader):
                logits = self.get_output(batch).cpu()
                score = torch.softmax(logits, dim=1)
                y_score = torch.cat((y_score, score))
                y_true = torch.cat((y_true, batch[f'label_{self.role}'].cpu()))
        results = metrics(y_true, y_score)
        if need_score:
            return results, y_true, y_score
        return results      


class Trainer_LaaB_S1(Trainer):
    def __init__(self, device, train_loader, val_loader, epoch, lr, model_save_path, log_save_path, tb_save_path):
        super().__init__(device, train_loader, val_loader, epoch, lr, model_save_path, log_save_path, tb_save_path)
    
    def get_loss(self, batch):
        return None
    
    def get_output(self, batch):
        return None

    def adaptive_loss_weight(self, ce_loss, logic_loss, last_layer):
        ce_grad_w, ce_grad_b = torch.autograd.grad(ce_loss, [last_layer.weight, last_layer.bias], retain_graph=True, create_graph=False)
        logic_grad_w, logic_grad_b = torch.autograd.grad(logic_loss, [last_layer.weight, last_layer.bias], retain_graph=True, create_graph=False)
        ce_grad = torch.cat([ce_grad_w.view(-1), ce_grad_b.view(-1)])
        logic_grad = torch.cat([logic_grad_w.view(-1), logic_grad_b.view(-1)])
        ce_norm, logic_norm = torch.norm(ce_grad), torch.norm(logic_grad)
        d_weight = ce_norm / (logic_norm + 1e-8)
        d_weight = torch.clamp(d_weight, 0.0, 1e3)
        return d_weight.detach().item()

    # In each mini-batch, R and E are trained alternately and asynchronously until convergence;
    # If R converges first, both R and E roll back to the state from 'patience' epochs ago,
    # then continue training E until convergence, and vice versa.
    def train_laab_s1(self, patience=10):
        min_loss_R, min_loss_E = float('inf'), float('inf')
        best_result_R, best_state_R, state_Rback, best_epoch_R, wait_R = None, None, None, 0, 0
        best_result_E, best_state_E, state_Eback, best_epoch_E, wait_E = None, None, None, 0, 0
        stop_R, stop_E = False, False
        keys = ['total', 'BCE', 'logic']
        for epoch_id in range(self.epoch):
            print('----epoch %d----' % (epoch_id+1))
            train_loss_R = {key: Averager() for key in keys}
            train_loss_E = {key: Averager() for key in keys}
            self.model_R.train()
            self.model_E.train()
            for batch in tqdm(self.train_loader):
                if not stop_R:
                    self.optimizer_R.zero_grad()
                    loss_R = self.get_loss(batch, role='R')
                    d_weight = self.adaptive_loss_weight(loss_R['BCE'], loss_R['logic'], self.model_R.mlp.mlp[-1])
                    loss_R['total'] = loss_R['BCE'] + d_weight * loss_R['logic']
                    loss_R['total'].backward()
                    self.optimizer_R.step()
                    for key in keys:
                        train_loss_R[key].add(loss_R[key].item())
                if not stop_E:
                    self.optimizer_E.zero_grad()
                    loss_E = self.get_loss(batch, role='E')
                    d_weight = self.adaptive_loss_weight(loss_E['BCE'], loss_E['logic'], self.model_E.mlp.mlp[-1])
                    loss_E['total'] = loss_E['BCE'] + d_weight * loss_E['logic']
                    loss_E['total'].backward()
                    self.optimizer_E.step()
                    for key in keys:
                        train_loss_E[key].add(loss_E[key].item())
            val_loss_R = self.valid_loss_laab_s1(self.val_loader, role='R')    # dict
            val_loss_E = self.valid_loss_laab_s1(self.val_loader, role='E')    # dict
            val_results_R = self.test_laab_s1(self.val_loader, role='R')
            val_results_E = self.test_laab_s1(self.val_loader, role='E')
            print('---Role R---')
            self.show_metrics(val_results_R, epoch_id, train_loss_R['total'], test=False)
            print('---Role E---')
            self.show_metrics(val_results_E, epoch_id, train_loss_E['total'], test=False)
            loss_writer_laab_s1(self.writer, train_loss_R, train_loss_E, val_loss_R, val_loss_E, epoch_id)
            # scheduler step
            if not stop_R:
                self.scheduler_R.step(val_loss_R['BCE'])
            if not stop_E:
                self.scheduler_E.step(val_loss_E['BCE'])
            # Check if this is the best model
            if not stop_R:
                if val_loss_R['BCE'] < min_loss_R:
                    min_loss_R = val_loss_R['BCE']
                    best_result_R = copy.deepcopy(val_results_R)
                    best_state_R = copy.deepcopy(self.model_R.state_dict())
                    best_epoch_R = epoch_id
                    if not stop_E:
                        state_Eback = copy.deepcopy(self.model_E.state_dict())
                        opt_Eback = copy.deepcopy(self.optimizer_E.state_dict())
                    wait_R = 0
            if not stop_E:
                if val_loss_E['BCE'] < min_loss_E:
                    min_loss_E = val_loss_E['BCE']
                    best_result_E = copy.deepcopy(val_results_E)
                    best_state_E = copy.deepcopy(self.model_E.state_dict())
                    best_epoch_E = epoch_id
                    if not stop_R:
                        state_Rback = copy.deepcopy(self.model_R.state_dict())
                        opt_Rback = copy.deepcopy(self.optimizer_R.state_dict())
                    wait_E = 0
            if not stop_R:
                if min_loss_R < val_loss_R['BCE']:
                    wait_R += 1
                    if wait_R >= patience:
                        print(f"Role R early stopping triggered at epoch {epoch_id+1}. Best epoch: {best_epoch_R+1}")
                        # Freeze R
                        stop_R = True
                        self.model_R.load_state_dict(best_state_R)
                        for param in self.model_R.parameters():
                            param.requires_grad = False
                        self.optimizer_R = None  # Stop optimizing R
                        # If E has not converged, roll back E's state
                        if not stop_E:
                            self.model_E.load_state_dict(state_Eback)
                            self.optimizer_E.load_state_dict(opt_Eback)
                            wait_E = 0  # Reset E's patience counter after rollback
            if not stop_E:
                if min_loss_E < val_loss_E['BCE']:
                    wait_E += 1
                    if wait_E >= patience:
                        print(f"Role E early stopping triggered at epoch {epoch_id+1}. Best epoch: {best_epoch_E+1}")
                        stop_E = True
                        self.model_E.load_state_dict(best_state_E)
                        for param in self.model_E.parameters():
                            param.requires_grad = False
                        self.optimizer_E = None  # Stop optimizing E
                        # If R has not converged, roll back R's state
                        if not stop_R:
                            self.model_R.load_state_dict(state_Rback)
                            self.optimizer_R.load_state_dict(opt_Rback)
                            wait_R = 0  # Reset R's patience counter after rollback
            if stop_R and stop_E:
                print("Both roles have converged. Ending training.")
                break
        # Save the best models
        torch.save(best_state_R, self.model_save_path.replace('.pt', '-R.pt'))
        torch.save(best_state_E, self.model_save_path.replace('.pt', '-E.pt'))
        print('----best results Role R----')
        self.show_metrics(best_result_R, best_epoch_R, train_loss_R['total'])
        print('----best results Role E----')
        self.show_metrics(best_result_E, best_epoch_E, train_loss_E['total'])
        self.writer.close()
        return best_epoch_R, best_epoch_E

    def valid_loss_laab_s1(self, val_loader, role='R'):
        self.model_R.eval()
        self.model_E.eval()
        val_loss = {key: Averager() for key in ['BCE', 'logic']}
        with torch.no_grad():
            for batch in tqdm(val_loader):
                loss_dict = self.get_loss(batch, role=role)
                for key in val_loss.keys():
                    val_loss[key].add(loss_dict[key].item())
        return {key: val_loss[key].get() for key in val_loss.keys()}
    
    def test_laab_s1(self, dataloader, role='R', need_score=False):
        self.model_R.eval()
        self.model_E.eval()
        y_true = torch.empty(0)
        y_score = torch.empty((0, 2))
        with torch.no_grad():
            for batch in tqdm(dataloader):
                logits = self.get_output(batch, role=role).cpu()
                if torch.isnan(logits).any():
                    print("NaN detected in logits")
                score = torch.softmax(logits, dim=1)
                y_score = torch.cat((y_score, score))
                y_true = torch.cat((y_true, batch[f'label_{role}'].cpu()))
        if torch.isnan(y_score).any():
            print("NaN detected in y_score before metrics calculation")
        results = metrics(y_true, y_score)
        if need_score:
            return results, y_true, y_score
        return results


class Trainer_LaaB_S2(Trainer):
    def __init__(self, device, train_loader, val_loader, epoch, lr, model_save_path, log_save_path, tb_save_path):
        super().__init__(device, train_loader, val_loader, epoch, lr, model_save_path, log_save_path, tb_save_path)
    
    def get_loss(self, batch):
        return None
    
    def get_output(self, batch):
        return None

    def adaptive_loss_weight(self, ce_loss, logic_loss, last_layer):
        ce_grad_w, ce_grad_b = torch.autograd.grad(ce_loss, [last_layer.weight, last_layer.bias], retain_graph=True, create_graph=False)
        logic_grad_w, logic_grad_b = torch.autograd.grad(logic_loss, [last_layer.weight, last_layer.bias], retain_graph=True, create_graph=False)
        ce_grad = torch.cat([ce_grad_w.view(-1), ce_grad_b.view(-1)])
        logic_grad = torch.cat([logic_grad_w.view(-1), logic_grad_b.view(-1)])
        ce_norm, logic_norm = torch.norm(ce_grad), torch.norm(logic_grad)
        d_weight = ce_norm / (logic_norm + 1e-8)
        d_weight = torch.clamp(d_weight, 0.0, 1e3)
        return d_weight.detach().item()
                    
    def train_laab_s2(self, patience=10):
        min_loss = float('inf')
        best_result, best_state_R, best_state_E = None, None, None
        best_epoch, wait = 0, 0
        keys = ['total', 'BCE_R', 'BCE_E', 'logic']
        for epoch_id in range(self.epoch):
            print('----epoch %d----' % (epoch_id+1))
            train_loss = {key: Averager() for key in keys}
            self.model_R.train()
            self.model_E.train()
            for batch in tqdm(self.train_loader):
                self.optimizer.zero_grad()
                loss_dict = self.get_loss(batch)
                d_weight_R = self.adaptive_loss_weight(loss_dict['BCE_R'], loss_dict['logic'], self.model_R.mlp.mlp[-1])
                d_weight_E = self.adaptive_loss_weight(loss_dict['BCE_E'], loss_dict['logic'], self.model_E.mlp.mlp[-1])
                d_weight = (d_weight_R + d_weight_E) / 2.0
                loss_dict['total'] = loss_dict['BCE_R'] + loss_dict['BCE_E'] + d_weight * loss_dict['logic']
                loss_dict['total'].backward()
                self.optimizer.step()
                for key in keys:
                    train_loss[key].add(loss_dict[key].item())
            val_loss = self.valid_loss_laab_s2(self.val_loader)    # dict
            val_results = self.test_laab_s2(self.val_loader, role='R')
            self.show_metrics(val_results, epoch_id, train_loss['total'], test=False)
            self.Training_log(val_results, epoch_id, train_loss['total'], test=False)
            for key, value in train_loss.items():
                self.writer.add_scalar(f"Train_Loss/{key}", value.get(), epoch_id)
            for key, value in val_loss.items():
                self.writer.add_scalar(f"Val_Loss/{key}", value, epoch_id)
            self.scheduler.step(val_loss['BCE_R'])
            # Check if this is the best model
            if val_loss['BCE_R'] < min_loss:
                min_loss = val_loss['BCE_R']
                best_result = copy.deepcopy(val_results)
                best_state_R = copy.deepcopy(self.model_R.state_dict())
                best_state_E = copy.deepcopy(self.model_E.state_dict())
                best_epoch = epoch_id
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"Early stopping triggered at epoch {epoch_id+1}. Best epoch: {best_epoch+1}")
                    break
        # Save the best models
        torch.save(best_state_R, self.model_save_path.replace('.pt', '-R.pt'))
        torch.save(best_state_E, self.model_save_path.replace('.pt', '-E.pt'))
        print('----best results----')
        self.show_metrics(best_result, best_epoch, train_loss['total'])
        self.writer.close()
        return best_epoch
    
    def valid_loss_laab_s2(self, val_loader):
        self.model_R.eval()
        self.model_E.eval()
        val_loss = {key: Averager() for key in ['BCE_R', 'BCE_E', 'logic']}
        with torch.no_grad():
            for batch in tqdm(val_loader):
                loss_dict = self.get_loss(batch)
                for key in val_loss.keys():
                    val_loss[key].add(loss_dict[key].item())
        return {key: val_loss[key].get() for key in val_loss.keys()}
    
    def test_laab_s2(self, dataloader, role='R', need_score=False):
        self.model_R.eval()
        self.model_E.eval()
        y_true = torch.empty(0)
        y_score = torch.empty((0, 2))
        with torch.no_grad():
            for batch in tqdm(dataloader):
                logits = self.get_output(batch, role=role).cpu()
                score = torch.softmax(logits, dim=1)
                y_score = torch.cat((y_score, score))
                y_true = torch.cat((y_true, batch[f'label_{role}'].cpu()))
        results = metrics(y_true, y_score)
        if need_score:
            return results, y_true, y_score
        return results

    def test_laab_s2_e2r(self, dataloader, need_score=False):
        self.model_R.eval()
        self.model_E.eval()
        y_true = torch.empty(0)
        y_score = torch.empty((0, 2))
        with torch.no_grad():
            for batch in tqdm(dataloader):
                logits = self.get_output(batch, role='E').cpu()
                score = torch.softmax(logits, dim=1)
                # Flip the score if R and E labels disagree
                label_R = batch['label_R'].cpu()
                label_E = batch['label_E'].cpu()
                mask = (label_R != label_E).unsqueeze(1)
                score_flipped = score[:, [1, 0]]
                score = torch.where(mask, score_flipped, score)
                y_score = torch.cat((y_score, score))
                y_true = torch.cat((y_true, label_R))
        results = metrics(y_true, y_score)
        if need_score:
            return results, y_true, y_score
        return results    
