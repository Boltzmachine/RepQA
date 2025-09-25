import os
import random
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import get_peft_model, LoraConfig, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer, DataCollatorForCompletionOnlyLM
from coolname import generate_slug

from src.dataset import get_hf_dataset

import hydra

@hydra.main(config_path="config", config_name="patientllm", version_base=None)
def main(cfg):
    model = AutoModelForCausalLM.from_pretrained(
        # cfg.model_id,
        "outputs/quixotic-giraffe/checkpoint-1000/",
        load_in_8bit=cfg.nbit==8,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    
    input_text = "CDC is working with prevention partners to prioritize efforts"
    input_ids = tokenizer(input_text, return_tensors="pt").to(model.device)
    
    outputs = model.generate(**input_ids, max_new_tokens=512)
    print(tokenizer.batch_decode(outputs, skip_special_tokens=True)[0])


if __name__ == "__main__":
    main()