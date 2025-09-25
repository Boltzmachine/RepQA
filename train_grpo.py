import os
import re
import hydra
import json
import torch.nn as nn
from datasets import load_dataset
import torch
from torch.utils.data import DataLoader
from trl import GRPOConfig, GRPOTrainer
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.utils import is_sagemaker_mp_enabled
from transformers.trainer import nested_detach
from peft import get_peft_model, LoraConfig, prepare_model_for_kbit_training, PeftConfig
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from lightning.pytorch.loggers import WandbLogger
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from coolname import generate_slug
from src.dataset import apply_chat_template, get_grpo_dataset
from src.metrics import flesch_kincaid_grade, professional_language_score
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import BasePredictionWriter
from fsspec import url_to_fs
from src.api import submit_to_client

from grpo_trainer import GRPOModel


class PredictionWriter(BasePredictionWriter):
    def __init__(self, out_path):
        super().__init__()
        self.out_path = out_path
        self.predictions = {}

    def write_on_batch_end(
        self, trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx
    ):
        self.predictions |= prediction
        json.dump(self.predictions, open(self.out_path, 'w'), indent=4)

    def write_on_epoch_end(self, trainer, pl_module, predictions, batch_indices):
        json.dump(self.predictions, open(self.out_path, 'w'), indent=4)


class HfModelCheckpoint(ModelCheckpoint):
    # def __init__(self, *args, **kwargs):
    #     super().__init__(*args, **kwargs)

    def _save_checkpoint(self, trainer, filepath: str) -> None:
        super()._save_checkpoint(trainer, filepath)
        hf_save_dir = self._get_hf_filepath(filepath)
        if trainer.is_global_zero:
            trainer.lightning_module.model.save_pretrained(hf_save_dir)
    
    # https://github.com/Lightning-AI/lightning/pull/16067
    def _remove_checkpoint(self, trainer, filepath: str) -> None:
        super()._remove_checkpoint(trainer, filepath)
        hf_save_dir = self._get_hf_filepath(filepath)
        if trainer.is_global_zero:
            fs, _ = url_to_fs(hf_save_dir)
            if fs.exists(hf_save_dir):
                fs.rm(hf_save_dir, recursive=True)
                
    def _get_hf_filepath(self, filepath):
        dirname = os.path.dirname(os.path.dirname(filepath))
        filename = os.path.basename(filepath).replace(".ckpt", "")
        filepath = os.path.join(dirname, f"hf_{filename}")
        return filepath

class DataCollator:
    def __init__(self, tokenizer, max_seq_length=768):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __call__(self, examples):
        prompts = [x["prompt"] for x in examples]
        prompt_inputs = self.tokenizer(
            prompts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False, truncation=True, max_length=self.max_seq_length
        )
        batch = {
            "prompt_inputs": prompt_inputs,
            "inputs": examples
        }
        for key in ['ind', 'question', 'answer']:
            if key not in examples[0]:
                continue
            batch[key] = [x[key] for x in examples]
        return batch
        
def reward_flesch_kincaid_grade(completions, **kwargs):
    kwargs['return_charmaps'] = False
    rewards = [flesch_kincaid_grade(completion, return_charmaps=kwargs.get('return_charmaps', False)) for completion in completions]
    if kwargs.get('return_charmaps', False):
        scores = [output[0] for output in rewards]
        charmaps = [output[1] for output in rewards]
        rewards = [-abs(score - 6) for score in scores]
        return rewards, charmaps
    else:
        rewards = [-abs(output - 6) for output in rewards]
    return rewards

def reward_professional_language_score(completions, **kwargs):
    outputs = [professional_language_score(completion, return_charmaps=kwargs.get('return_charmaps', False)) for completion in completions]
    if kwargs.get('return_charmaps', False):
        scores = [output[0] for output in outputs]
        charmaps = [output[1] for output in outputs]
        rewards = [-abs(score - 0) for score in scores]
        return rewards, charmaps
    else:
        rewards = [-abs(output - 0) for output in outputs]
        return rewards

class reward_generation_length:
    def __init__(self, tokenizer, max_length=63.123):
        self.max_length = max_length
        self.tokenizer = tokenizer
        self.__name__ = "reward_generation_length"

    def __call__(self, completions, **kwargs):
        rewards = [-0.1*max(0, len(self.tokenizer.tokenize(completion)) - self.max_length) for completion in completions]
        return rewards
    
class reward_informative:
    def __init__(self, model_id, ref_answer=False):
        from openai import OpenAI
        self.client = OpenAI(
            #base_url="http://localhost:8000/v1",
            #api_key="token-abc123",
            api_key=os.environ.get("OPENAI_API_KEY"),
        )
        self.__name__ = "reward_informative"
        self.model_id = model_id
        self.max_attempt = 5
        self.ref_answer = ref_answer
        if ref_answer:
            self.prompt = 'Given a response to a question, you are required to judge if it is accuracy according to the reference answer. Output a score between 1 and 5, where 1 means "not at all accurate" and 5 means "very accurate". Output your score directly. Do not include any other text.\nQuestion: {}\nResponse:'
        else:
            self.prompt = 'Given a response to a question, you are required to judge if it is a useful answer. For example, responses like "I do not have enough information" and "I can provide general information regarding the topic" (but actually no useful information at all) are not useful answer because it gives no solution to the question. Some answers that just rephrases the question without giving specific extra information should be considered as not useful as well. Answer yes if it is useful or no otherwise.'
        self.scale = 50

        # self.models = ['gpt-4o-mini', 'gpt-4.1-mini', 'gpt-3.5-turbo']
    
    def __call__(self, completions, **kwargs):
        rewards = []
        for prompt, response, question, answer in zip(kwargs['prompts'], completions, kwargs['questions'], kwargs['answers']):
            attempt = 0
            if self.ref_answer:
                prompt = self.prompt.format(question) + response
                raise
            else:
                prompt =  "Question: {}\nResponse: ".format(question) + response
            messages=[
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": prompt}
            ]
            while attempt < self.max_attempt:
                try:
                    completion = submit_to_client("gpt-4.1-mini", messages).lower()[:5]
                    break
                except:
                    attempt += 1
                    print("Communication Error!")
            if attempt == self.max_attempt:
                print("Max Attempt Reached!")
                rewards.append(-0.5 * scale)
            else:
                score = self.reward_from_completion(completion)
                rewards.append(score)
        return rewards

    def reward_from_completion(self, completion):
        if self.ref_answer:
            raise
        else:
            scale = self.scale
            if 'yes' in completion:
                score = 0
            elif 'no' in completion:
                score = -1 * scale
            else:
                score = -0.5 * scale
        return score

class reward_agent:
    def __init__(self, model_id, ref_answer=False):
        from openai import OpenAI
        self.client = OpenAI(
            #base_url="http://localhost:8000/v1",
            #api_key="token-abc123",
            api_key=os.environ.get("OPENAI_API_KEY"),
        )
        self.__name__ = "reward_agent"
        self.model_id = model_id
        self.max_attempt = 5
        self.ref_answer = ref_answer
        self.prompt = 'Given a response to a question, you are required to judge if it is accuracy according to the reference answer. Output a score between 1 and 5, where 1 means "not at all accurate" and 5 means "very accurate". Output your score directly. Do not include any other text.\nQuestion: {}\nResponse:'
    
    def __call__(self, completions, **kwargs):
        rewards = []
        
        for prompt, response, question, answer in zip(kwargs['prompts'], completions, kwargs['questions'], kwargs['answers']):
            attempt = 0
            while attempt < self.max_attempt:
                try:
                    if self.ref_answer:
                        prompt = self.prompt.format(question) + response
                        raise
                    else:
                        prompt =  self.prompt.format(question) + response
                    completion = self.client.chat.completions.create(
                        #model="NousResearch/Meta-Llama-3-8B-Instruct",
                        model="gpt-4o-mini",
                        messages=[
                            {"role": "user", "content": prompt}
                        ]
                    ).choices[0].message.content.lower()[:5]
                    break
                except:
                    attempt += 1
                    print("Communication Error!")
            
            rewards.append(score)
        return rewards


@hydra.main(config_path="config", config_name="patientllm", version_base=None)
def main(cfg):
    seed_everything(cfg.seed)
    model = ref_model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        load_in_8bit=cfg.nbit==8,
        torch_dtype=torch.bfloat16 if cfg.nbit == 16 else None,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    collate_fn = DataCollator(tokenizer)
    num_workers = 4 if os.environ.get("WANDB_MODE", "enabled") != "disabled" else 0

    if cfg.stage == 'predict':
        predict_dataset = get_grpo_dataset(cfg, tokenizer, cfg.source, split=False, full=True)

        predict_loader = DataLoader(
            predict_dataset,
            batch_size=1,
            num_workers=num_workers,
            collate_fn=collate_fn,
            shuffle=False
        )
    else:
        if cfg.source == 'mixed':
            train_dataset, eval_dataset1 = get_grpo_dataset(cfg, tokenizer, source='online')
            eval_dataset2 = get_grpo_dataset(cfg, tokenizer, source='human', split=False)
            eval_dataset = [eval_dataset1, eval_dataset2]
        else:
            train_dataset, eval_dataset = get_grpo_dataset(cfg, tokenizer, cfg.source)

        train_loader = DataLoader(
            train_dataset,
            batch_size=1,
            num_workers=num_workers,
            collate_fn=collate_fn,
            shuffle=True,
        )

        if cfg.source == 'mixed':
            val_loader = [DataLoader(
                eval_dataset_,
                batch_size=1,
                num_workers=num_workers,
                collate_fn=collate_fn,
                shuffle=False,
            ) for eval_dataset_ in eval_dataset]
        else:
            val_loader = DataLoader(
                eval_dataset,
                batch_size=1,
                num_workers=num_workers,
                collate_fn=collate_fn,
                shuffle=False,
            )

    while True:
        run_name = generate_slug(2)
        output_dir = f"outputs/{run_name}"
        if not os.path.exists(output_dir):
            break
    print(f"Run name: {run_name}")
    
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    reward_funcs = [
        reward_professional_language_score,
        reward_flesch_kincaid_grade,
        reward_generation_length(tokenizer, 120),
        reward_informative(cfg.model_id),
    ]

    if cfg.checkpoint is not None:
        if cfg.checkpoint.endswith(".ckpt"):
            model = GRPOModel.load_from_checkpoint(
                cfg.checkpoint,
                model=model,
                ref_model=None,
                lr=cfg.lr,
                reward_funcs=reward_funcs,
                tokenizer=tokenizer,
                beta=cfg.beta,
                num_generations=cfg.num_generations,
                token_level=cfg.token_level,
                strict=False,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                cfg.checkpoint,
                load_in_8bit=cfg.nbit==8,
                torch_dtype=torch.bfloat16 if cfg.nbit == 16 else None,
                device_map="auto",
            )
            model = GRPOModel(
                model,
                ref_model=ref_model,
                lr=cfg.lr,
                reward_funcs=reward_funcs,
                tokenizer=tokenizer,
                beta=cfg.beta,
                num_generations=cfg.num_generations,
                token_level=cfg.token_level,
            )
    else:
        ref_model = None
        model = GRPOModel(
            model,
            ref_model=ref_model,
            lr=cfg.lr,
            reward_funcs=reward_funcs,
            tokenizer=tokenizer,
            beta=cfg.beta,
            num_generations=cfg.num_generations,
            token_level=cfg.token_level,
        )

    output_dir = "outputs"
    logger = WandbLogger(name=cfg.run_name, project="patientllm", save_dir=output_dir, id=cfg.resume_id, group='post')
    callbacks = [LearningRateMonitor(logging_interval='step')]

    if cfg.source == 'mixed':
        callbacks.append(
            HfModelCheckpoint(monitor='val/0/reward', mode='max', save_last=True, filename='best0'),
        )
        callbacks.append(
            HfModelCheckpoint(monitor='val/1/reward', mode='max', save_last=False, filename='best1'),
        )
    else:
        callbacks.append(
            HfModelCheckpoint(monitor='val/0/reward', mode='max', save_last=True, filename='best0'),
        )

    if cfg.stage == 'predict':
        if cfg.out_path is None:
            raise ValueError("Please provide an output path for prediction.")
        callbacks.append(
            PredictionWriter(cfg.out_path)
        )

    num_devices = torch.cuda.device_count()
    trainer = Trainer(
        max_steps=cfg.max_steps,
        logger=logger,
        # fast_dev_run=1,
        val_check_interval=500,
        callbacks=callbacks,
        strategy="auto" if num_devices <= 1 else "ddp",
        devices="auto" if num_devices <= 1 else num_devices,
        gradient_clip_val=0.5,
        # **nbit_training,
        use_distributed_sampler=False,
    )

    # trainer.fit(model, train_loader, val_loader)
    # trainer.save_checkpoint("debug.ckpt")

    if cfg.stage == "fit":
        trainer.fit(model, train_loader, val_loader)
    elif cfg.stage == "validate":
        trainer.validate(model, val_loader)
    elif cfg.stage == "predict":
        trainer.predict(model, predict_loader)
    elif cfg.stage == "save":
        model = model.model.merge_and_unload()
        model.save_pretrained(cfg.out_path)
        tokenizer.save_pretrained(cfg.out_path)
    else:
        raise ValueError(f"Unknown stage: {cfg.stage}")
    
    # training_args = GRPOConfig(
    #     output_dir=output_dir,
    #     run_name=run_name,
    #     do_train=True,
    #     do_eval=True,
    #     eval_strategy="steps",
    #     logging_steps=cfg.logging_steps,
    #     save_steps=cfg.logging_steps,
    #     max_steps=cfg.max_steps,
    #     optim="adamw_torch",
    #     learning_rate=cfg.lr,
    #     lr_scheduler_type='constant',
    #     max_grad_norm=0.5,
    #     # packing=True,
    #     save_total_limit=2,
    #     load_best_model_at_end=True,
    #     auto_find_batch_size=True,
    #     report_to="wandb",
    #     seed=42,
    #     data_seed=42,
    # )
    
    # trainer = MyGRPOTrainer(
    #     model=model,
    #     reward_funcs=reward_flesch_kincaid_grade,
    #     peft_config=peft_config,
    #     args=training_args,
    #     processing_class=tokenizer,
    #     train_dataset=train_dataset,
    #     eval_dataset=eval_dataset,
    # )
    # trainer.train()
    
    
if __name__ == "__main__":
    main()
