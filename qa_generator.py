import sys
import os
import torch
from vllm import LLM, SamplingParams
# from transformers import pipeline, QuantoConfig, AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import numpy as np
from tqdm import tqdm
import json
import re

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def apply_prompt2(list_of_texts):
    return ['''<|begin_of_text|><|start_header_id|>system<|end_header_id|>You are a helpful assistant<|eot_id|><|start_header_id|>user<|end_header_id|>This is a document relating to health, generate 5 questions and answers from this chunk of document. Make both the generated questions and answers more diverse and varied. Structure your response in Q1:, A1:, etc.: {}<|eot_id|><|start_header_id|>assistant<|end_header_id|>'''.format(text)
    for text in list_of_texts]

def is_venv():
    return (hasattr(sys, 'real_prefix') or
            (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix))

print("This is running in a virtual environment: {}".format(is_venv()))

data_root = f"data/all_txt"
all_files = os.listdir(data_root)

llm = LLM(
    download_dir="./scripts/vllm_cache",
    model="hugging-quants/Meta-Llama-3.1-70B-Instruct-GPTQ-INT4",
    gpu_memory_utilization=0.6,
    dtype="bfloat16",
    tensor_parallel_size=2,
    enforce_eager=True
)
# tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-70B-Instruct", use_fast=True)

for file_name in all_files:
    if file_name == "HIV_01.txt":
        continue
    try:
        save_path = f'data/qa/qna_{file_name}.json'
        if os.path.exists(save_path):
            print(f"Skip {file_name}")
            continue

        print(f"Processing {file_name}")
        
        with open(os.path.join(data_root, file_name), 'r') as file:
            content = file.read()

        # Iterate through each batch
        chunk_size = 2000
        batch_descriptions = {}
        for batch_index, i in enumerate(range(0, len(content), chunk_size)):
            batch_descriptions[batch_index] = content[i:i + chunk_size]

        list_of_texts = list(batch_descriptions.values())
        prompts_second = apply_prompt2(list_of_texts)

        sampling_params = SamplingParams(max_tokens=1000, temperature=0.35, top_p=0.9, top_k=35)
        results = []
        batch_size = 20
        
        ids = list(batch_descriptions.keys())
        contents = list(batch_descriptions.values())
        ids_batch = [ids[i:i + batch_size] for i in range(0, len(ids), batch_size)] 
        pattern = r"\d+\.\s+([A-Za-z\-\' ]+)"

        for ind, i in tqdm(enumerate(range(0, len(prompts_second), batch_size))):
            end = min(len(prompts_second), i + batch_size)

            batched_prompts = prompts_second[i:end]
            with torch.no_grad():
                outputs = llm.generate(batched_prompts, sampling_params)
            
            # inputs = tokenizer(batched_prompts, return_tensors="pt").to(device)
            # outputs = model.generate(
            #     inputs["input_ids"],
            #     max_length=1000,
            #     # length_penalty=-1.0,
            #     # num_beams=4,
            #     temperature=0.35,
            #     top_p=0.9,
            #     do_sample=True,
            #     attention_mask=inputs["attention_mask"],
            #     pad_token_id=tokenizer.eos_token_id,
            # )

            cleaned_response2 = []
            for ind_k, out in enumerate(outputs):
                qna_pairs = []
                # Extract Q&A pairs using regex
                matches = re.findall(
                    r"(Q\d+):\s*(.*?)\s*(A\d+):\s*(.*?)(?=(Q\d+:|$))", 
                    out.outputs[0].text, 
                    re.DOTALL
                )
                
                for match in matches:
                    try:
                        # Ensure we have valid match groups for Question and Answer
                        question = match[1].strip() if match[1] else "Question text missing"
                        answer = match[3].strip() if match[3] else "Answer text missing"
                        qna_pairs.append({"Question": question, "Answer": answer})
                    except IndexError:
                        print(f"Malformed Q&A pair detected and skipped: {match}")
                
                # Append the Q&A pairs to the cleaned response
                cleaned_response2.append({
                    "content": batch_descriptions[i+ind_k],
                    "QnA": qna_pairs
                }
                )
            results.extend(cleaned_response2)

        print("Saving the results")
        with open(save_path, 'w') as f:
            json.dump(results, f, indent=4)
    
    except RuntimeError as e:
        print(f"Error processing {file_name}: {e}")
