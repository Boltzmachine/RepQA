import os
import torch
import random
import numpy as np
import itertools
from torch import nn
from torch.optim.lr_scheduler import LambdaLR, _LRScheduler
from lightning import LightningModule
import clip
from transformers import BitsAndBytesConfig, AutoModelForCausalLM, LlavaForConditionalGeneration, AutoConfig, QuantoConfig
import torchmetrics
from collections import defaultdict
import pandas as pd
from peft import get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from accelerate.hooks import AlignDevicesHook

from hydra.utils import instantiate


def remove_hook_from_module(module: torch.nn.Module, recurse=False, hook_cls=AlignDevicesHook):

    if hasattr(module, "_hf_hook") and isinstance(module._hf_hook, hook_cls):
        module._hf_hook.detach_hook(module)
        delattr(module, "_hf_hook")

        if hasattr(module, "_old_forward"):
            module.forward = module._old_forward
            delattr(module, "_old_forward")

    if recurse:
        for child in module.children():
            remove_hook_from_module(child, recurse)

    return module

class WarmupScheduler(LambdaLR):
    def __init__(self, optimizer, warmup_steps, base_lr):
        self.warmup_steps = warmup_steps
        self.base_lr = base_lr
        super().__init__(optimizer, self.lr_lambda)

    def lr_lambda(self, step):
        if step < self.warmup_steps:
            return float(step) / float(max(1, self.warmup_steps))
        return 1.0


class PatientLLM(LightningModule):
    def __init__(
        self,
        model_id,
        tokenizer,
        learning_rate: float,
        ):
        super().__init__()
        self.model_id = model_id
        self.tokenizer = tokenizer
        self.save_hyperparameters()

        attn_implementation = "flash_attention_2" if (os.environ.get('WANDB_MODE') != "disabled" and torch.cuda.is_available()) else "sdpa"
        self.lm = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            attn_implementation=attn_implementation,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

        remove_hook_from_module(self.lm, recurse=True)
        self.lm.resize_token_embeddings(len(tokenizer))
        self.lm.generation_config.pad_token_id = tokenizer.pad_token_id
        self.tokenizer = tokenizer
        if self.peft_config is None:
            for param in self.lm.parameters():
                param.requires_grad = False
        else:
            self.lm = get_peft_model(self.lm, self.peft_config)
            
    def on_save_checkpoint(self, checkpoint):
        new_state_dict = {}
        for name, param in checkpoint['state_dict'].items():
            if name.startswith('lm.') or name.startswith('clip_model.'):
                continue
            new_state_dict[name] = param
        checkpoint['state_dict'] = new_state_dict

        if self.peft_config is not None:
            peft_params = get_peft_model_state_dict(self.lm)
            checkpoint['peft_model'] = peft_params

        super().on_save_checkpoint(checkpoint)

    def on_load_checkpoint(self, checkpoint):
        if 'peft_model' in checkpoint:
            set_peft_model_state_dict(self.lm, checkpoint.pop('peft_model'))
        super().on_load_checkpoint(checkpoint)

    def forward(self, voxels, chat, image, return_fmri_tokens =False, **kwargs):
       ...

    @torch.no_grad()
    def generate(self, **batch):
       ...

    def training_step(self, batch, batch_idx):
        loss = self.forward(**batch)
        self.log('train/loss', loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        ...
        
    def test_step(self, batch, batch_idx, dataloader_idx=0):
        ...
        

    def configure_optimizers(self):
        named_params_list = [self.voxel2clip.named_parameters(), self.projector.named_parameters()]
        if self.peft_config is not None:
            named_params_list.append(self.lm.named_parameters())
        if self.predict_fmri_token:
            named_params_list.append(self.fmri_head.named_parameters())
        if self.numerical_head:
            named_params_list.append(self.numerical_head_module.named_parameters())
        named_params_iter = itertools.chain(*named_params_list)
        def get_params_iter(*iterables):
            for it in iterables:
                for x in it:
                    yield x[1]
        params_iter = get_params_iter(*named_params_list)

        if getattr(self.voxel2clip, 'context_query', False):
            special_params_names = ['context_model']
            special_params = list(filter(lambda x: x[0] in special_params_names, named_params_iter))
            regular_params = list(filter(lambda x: x[0] not in special_params_names, named_params_iter))
            optimizer = torch.optim.AdamW(
                [
                    {'params': [p for n, p in regular_params], 'lr': self.learning_rate},
                    {'params': [p for n, p in special_params], 'lr': 1e-5},
                ],
                lr=self.learning_rate,
            )
        elif self.args.lin0_only:
            optimizer = torch.optim.AdamW(self.voxel2clip.lin0.parameters(), lr=self.learning_rate)
        elif self.args.offsets_only:
            optimizer = torch.optim.AdamW(self.voxel2clip.offsets.parameters(), lr=self.learning_rate)
        else:
            optimizer = torch.optim.AdamW(params_iter , lr=self.learning_rate)

        if self.args.scheduler == "cosine_annealing_restart":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=8000, T_mult=1)
        # warmup_steps = 1200
        # scheduler = WarmupScheduler(optimizer, warmup_steps, base_lr=self.learning_rate)
        if self.args.scheduler is None:
            return optimizer
        else:
            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'scheduler': scheduler,
                    'interval': 'step',  # called after every training step
                    'frequency': 1,
                }
            }