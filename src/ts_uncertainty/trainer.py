import inspect
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ts_uncertainty.logger import TrainingLogger
from ts_uncertainty.lr_finder import LRFinder


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, metric):
        if self.best is None or metric < self.best - self.min_delta:
            self.best = metric
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


class Trainer:
    """Training loop for Torch model
    """
    
    def __init__(self,
                 model:nn.Module,
                 criterion,
                 optimizer,
                 model_path:str,
                 log_path:str,
                 device:torch.device | str | None=None,
                 status_bar:bool=True,
                 forecast_kwargs:dict | None=None,
                 ):
        """
        forecast_kwargs: None calls ``model(context, future_covariates=..., prediction_length=H)``;
            a dict calls ``model.forecast(..., **forecast_kwargs)`` in training and validation, e.g.
            ``{"autoregressive": True, "feed_median": False}`` (see ``TiRex2Model.forecast`` /
            ``TimesFM3Model.forecast``).
        """
        self.forecast_kwargs = forecast_kwargs

        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        device = torch.device(device)
        self.model = model.to(device)
        self.device = device
        self.criterion = criterion
        self.optimizer = optimizer
        self.model_path = model_path
        self.log_path = log_path
        self.scheduler = None
        self.train_loader = None
        self.val_loader = None
        self.lr_from_finder = None
        self.history = {"train_loss": [], "val_loss": []}
        self.status_bar = status_bar

        # make sure the model / log directories exist (create them if not)
        for name, path in (("model_path", self.model_path), ("log_path", self.log_path)):
            if os.path.exists(path) and not os.path.isdir(path):
                raise ValueError(f"{name} {path!r} exists but is not a directory")
            os.makedirs(path, exist_ok=True)

        self.model_best_path = os.path.join(self.model_path, 'best_model.pth')
        self.model_last_path = os.path.join(self.model_path, 'last_model.pth')
        self.writer = TrainingLogger(log_dir=self.log_path)


    def reset(self):
        """Restores the model and optimizer to their initial states."""
        raise NotImplementedError('Reset not implemented!')
        # self.model.load_state_dict(self.state_cacher.retrieve("model"))
        # self.optimizer.load_state_dict(self.state_cacher.retrieve("optimizer"))
        # self.model.to(self.device)        
        
    def train_epoch(self,
                    epoch_idx:int,
                    use_clipping:bool=False,
                    clipping_max_norm:float=1.0,
                    fraction_log_interval:int=10
                    ):
        """train one epoch

        Args:
            train_loader (_type_): _description_
            val_loader (_type_): _description_
        """
        self.model.train()  # Set model to train mode
        train_loss = 0.0
        length_train_loader = len(self.train_loader)
        batch_bar_train = tqdm(self.train_loader, total=length_train_loader,
                               leave=False, position=1, desc='Batches Train',
                                disable=not self.status_bar)
        for i, batch in enumerate(batch_bar_train):
            # zero gradients
            self.optimizer.zero_grad()

            # Forward + backward pass
            loss = self._forward_backward(batch)

            if use_clipping:
                # gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), clipping_max_norm)
            self.optimizer.step()

            batch_bar_train.set_postfix(train_loss=loss)
            train_loss += loss
            
            # log train losses inside batches
            log_interval = max(1, length_train_loader // fraction_log_interval)  # >= 1 also for short epochs
            if (i + 1) % log_interval == 0:
                global_step = epoch_idx*length_train_loader+i
                self.writer.log_batch_metrics(
                    epoch=epoch_idx,
                    batch=i,
                    global_step=global_step,
                    metrics={'train_loss': train_loss / (i + 1)}  # mean over the batches so far
                )
        train_loss /= length_train_loader
        
        # scheduler step
        if self.scheduler is not None:
            self.scheduler.step()
        
        # Validation loss
        self.model.eval()  # Set model to eval mode
        with torch.no_grad():
            val_loss = 0.0
            length_val_loader = len(self.val_loader)
            batch_bar_val = tqdm(self.val_loader, total=length_val_loader,
                                   leave=False, position=1, desc='Batches Val',
                                     disable=not self.status_bar)
            for i, batch in enumerate(batch_bar_val):
                out, y = self._forecast(batch)
                loss = self.criterion(out, y)

                batch_bar_val.set_postfix(val_loss=loss.item())
                val_loss += loss.item()
            val_loss /= length_val_loader

        return train_loss, val_loss

    def _forward_backward(self, batch: dict) -> float:
        """Loss of one training batch, with gradients accumulated in the model; returns the loss.

        Autoregressive with detach (the default): one backward per rollout step, so only one
        step's graph is in memory. Each step's loss is weighted by its share of the valid
        target values, so loss and gradients equal one backward over the whole horizon.
        """
        kw = self.forecast_kwargs or {}
        if not (kw.get("autoregressive", False) and kw.get("detach", True)):
            out, y = self._forecast(batch)
            loss = self.criterion(out, y)
            loss.backward()
            return loss.item()

        y = batch["target"].to(self.device)  # (B, Vt, H)
        fc = batch.get("future_covariates")
        fc = None if fc is None else fc.to(self.device)
        n_valid = (~torch.isnan(y)).sum().clamp_min(1)
        rollout_kw = {k: v for k, v in kw.items() if k != "autoregressive"}
        total = 0.0
        for q, start, end in self.model.rollout(batch["context"].to(self.device), future_covariates=fc,
                                                prediction_length=y.shape[-1], **rollout_kw):
            y_k = y[..., start:end]
            loss_k = self.criterion(q, y_k) * ((~torch.isnan(y_k)).sum() / n_valid)
            loss_k.backward()
            total += loss_k.item()
        return total

    def _forecast(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """(prediction, target) for one batch dict from ``make_dataloaders``, on self.device."""
        y = batch["target"].to(self.device)  # (B, Vt, H)
        context = batch["context"].to(self.device)  # (B, Vt, T)
        fc = batch.get("future_covariates")
        fc = None if fc is None else fc.to(self.device)  # (B, C, T + H)
        if self.forecast_kwargs is None:
            out = self.model(context, future_covariates=fc, prediction_length=y.shape[-1])
        else:
            out = self.model.forecast(context, future_covariates=fc, prediction_length=y.shape[-1],
                                      **self.forecast_kwargs)
        return out, y

    def train(self,
              train_dataloader,
              val_dataloader=None,
              num_epochs=100,
              use_clipping:bool=False,
              clipping_max_norm:float=1.0,
              early_stop_patience:int=10,
              use_scheduler:bool=True,
              scheduler_exp_gamma:float=0.99,
              **kwargs):
        """ training the torch model

        Args:
            train_dataset (_type_): _description_
            val_dataset (_type_): _description_
            num_epochs (int, optional): _description_. Defaults to 100.
        """
        # set scheduler
        if use_scheduler:
            # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5000, gamma=0.1)
            self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=scheduler_exp_gamma)

        # save the model definition and hyperparameters to the start of the log file      
        hparams = {
            'num_epochs': num_epochs,
            'model_parameter_count': sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            'criterion': self.criterion.__class__.__name__,
            'optimizer': self.optimizer.__class__.__name__,
            'optimizer_parameters': str(self.optimizer.param_groups),
            'scheduler': self.scheduler.__class__.__name__ if self.scheduler is not None else None,
            'scheduler_parameters': str(self.scheduler.state_dict()) if self.scheduler is not None else None,
            'clipping': use_clipping,
            'clipping_max_norm': clipping_max_norm,
            'forecast_kwargs': str(self.forecast_kwargs),
        }
        self.writer.log_hyperparameters(hparams)
                                  
        # Dataloaders
        self.train_loader = train_dataloader
        self.val_loader = val_dataloader
        
        # training loop
        early_stopper = EarlyStopping(patience=early_stop_patience, min_delta=1e-4)
        best_val_loss = float('inf')
        epoch_bar = tqdm(range(num_epochs), total=num_epochs, leave=True, position=0, desc='Epochs')
        for epoch in epoch_bar:
            # train one epoch
            train_loss, val_loss = self.train_epoch(epoch, use_clipping, clipping_max_norm)
                                       
            # save best model
            if best_val_loss > val_loss:
                torch.save(self.model.state_dict(), self.model_best_path)
                best_val_loss = val_loss

            # log losses
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            epoch_bar.set_postfix(train_loss=train_loss, val_loss=val_loss,)
            self.writer.log_epoch_metrics(
                epoch=epoch + 1,
                metrics={
                    'train_loss': train_loss, 
                    'val_loss': val_loss,
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                }
            )
            # just in case, so we can continue training from the last epoch
            torch.save(self.model.state_dict(), self.model_last_path) # save last model

            if early_stopper(val_loss):
                print(f"Early stopping at epoch {epoch}")
                break

    def plot_loss(self, log_lr=True):
        """Plots the losses.

        Arguments:
            log_lr (bool, optional): True to plot the learning rate in a logarithmic
                scale; otherwise, plotted in a linear scale. Default: True.
        """

        # Get the data to plot from the history dictionary.
        train_losses = self.history["train_loss"]
        val_losses = self.history["val_loss"]
        epochs = list(range(len(train_losses)))

        # Plot loss as a function of the learning rate
        fig, ax = plt.subplots()
        ax.plot(epochs, train_losses, label='train')
        ax.plot(epochs, val_losses, label='val')
        if log_lr:
            ax.set_xscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend(loc="upper right")
        #ax.grid()

        return fig

    def lr_range_val(self, train_dataset, val_dataset=None, batch_size=32, **kwargs):

        lr_finder = LRFinder(self.model, self.optimizer, self.criterion, self.device, memory_cache=True)
        lr_train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        if val_dataset is not None:
            lr_val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
        else:
            lr_val_loader = None
        # make the test
        lr_finder.range_test(lr_train_loader, val_loader=lr_val_loader, end_lr=100, num_iter=100, **kwargs)
        # create plot and find minimum lr
        lr_fig = lr_finder.plot()
        lr_idx_lowest = np.array(lr_finder.history["loss"]).argmin()
        lr_loss_low = lr_finder.history["loss"][lr_idx_lowest]
        self.lr_from_finder = lr_finder.history["lr"][lr_idx_lowest]
        print(f'Lowest loss at {lr_loss_low:.6f} at Learning Rate {self.lr_from_finder:.6f}')
        # dont forget to reset model and optimizer to initial states
        lr_finder.reset()
        
        plt.show()
        return lr_fig, self.lr_from_finder

    def lr_range_test(self, train_dataset, test_dataset=None, batch_size=32, **kwargs):
        # Compatibility wrapper around renamed validation API.
        return self.lr_range_val(train_dataset, val_dataset=test_dataset, batch_size=batch_size, **kwargs)
    
    def lr_update(self, new_lrs=None):
        if new_lrs is None:
            if self.lr_from_finder is None:
                raise ValueError('New lr not set. Run lr_range_test or define new lr.')
            new_lrs = self.lr_from_finder
        
        if not isinstance(new_lrs, list):
            new_lrs = [new_lrs] * len(self.optimizer.param_groups)
        if len(new_lrs) != len(self.optimizer.param_groups):
            raise ValueError(
                "Length of `new_lrs` is not equal to the number of parameter groups "
                + "in the given optimizer"
            )
        for param_group, new_lr in zip(self.optimizer.param_groups, new_lrs):
            param_group["lr"] = new_lr    
    
    

    