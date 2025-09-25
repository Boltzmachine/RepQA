import os
import random
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import get_peft_model, LoraConfig, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer, DataCollatorForCompletionOnlyLM
from coolname import generate_slug
from huggingface_hub import login
from src.dataset import apply_chat_template, get_qa_dataset

import hydra


class DataCollator(DataCollatorForCompletionOnlyLM):
    def __init__(self, tokenizer, max_seq_length=1024):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __call__(self, examples):
        for i, example in enumerate(examples):
            length = len(example['input_ids'])
            if length <= self.max_seq_length:
                start_pos = 0
            else:
                start_pos = random.randint(0, length - self.max_seq_length)
            end_pos = min(start_pos + self.max_seq_length, length)
            examples[i] = {
                k: v[start_pos:end_pos] for k, v in example.items()
            }
        batch = self.tokenizer.pad(examples, return_tensors="pt")
        labels = batch["input_ids"].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        batch["labels"] = labels
        return batch
        

@hydra.main(config_path="config", config_name="patientllm", version_base=None)
def main(cfg):
    # login()
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        load_in_8bit=cfg.nbit==8,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    while True:
        run_name = generate_slug(2)
        output_dir = f"outputs/{run_name}"
        if not os.path.exists(output_dir):
            break
    print(f"Run name: {run_name}")
    
    training_args = SFTConfig(
        output_dir,
        run_name=run_name,
        do_train=True,
        do_eval=True,
        eval_strategy="steps",
        logging_steps=cfg.logging_steps,
        save_steps=cfg.logging_steps,
        max_steps=cfg.max_steps,
        optim="adamw_torch",
        dataset_text_field='content',
        learning_rate=cfg.lr,
        lr_scheduler_type='constant',
        # packing=True,
        save_total_limit=2,
        load_best_model_at_end=True,
        auto_find_batch_size=True,
        report_to="wandb",
    )
    
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules='all-linear',
        task_type="CAUSAL_LM",
    )
    
    train_dataset, eval_dataset = get_qa_dataset(tokenizer)
    
    trainer = SFTTrainer(
        model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
        peft_config=peft_config,
        data_collator=DataCollator(tokenizer),
    )
    
    trainer.train()
    
    
if __name__ == "__main__":
    main()
