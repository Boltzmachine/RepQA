import os

import re
import json
from tqdm import tqdm
import numpy as np
from src.dataset import get_qa_dataset, apply_chat_template
import itertools

import torch
from transformers import QuantoConfig, AutoModelForCausalLM, AutoTokenizer
from metrics import get_all_metrics

from sentence_transformers import SentenceTransformer

import argparse

in_context = False

def calculate_metrics(predictions, reference_answers):
    metrics = get_all_metrics()["coco-caption"]

    for name, metric in metrics.items():
        metric.update(predictions, reference_answers)
    
    # Compute and print metrics
    bleu_score = metrics["bleu"].compute()
    meteor_score = metrics["meteor"].compute()
    rouge_score = metrics["rouge"].compute()
    cider_score = metrics["cider"].compute()

    return bleu_score, meteor_score, rouge_score, cider_score


def load_model_and_tokenizer(
    model_id="lmsys/vicuna-7b-v1.5", 
    nbit=8, 
    cache_dir,
    device=0
):
    attn_implementation = "flash_attention_2" if torch.cuda.is_available() else "sdpa"
    
    if nbit == 8:
        bnb_config = QuantoConfig()
    elif nbit == 16:
        bnb_config = None
    else:
        raise
    
    lm = AutoModelForCausalLM.from_pretrained(
        model_id,
        # cache_dir=cache_dir,
        # quantization_config=bnb_config,
        # attn_implementation=attn_implementation,
        # torch_dtype=torch.bfloat16,
        # device_map="auto",
        # device_map="cpu",
        load_in_8bit=True,
        device_map="cuda:0",
    )#.to(device)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    except:
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", use_fast=True)
        
    return lm, tokenizer


@torch.no_grad()
def generate_answer(question, model, tokenizer, max_length=1024, temperature=0.7, examples=None, device=0):
    message = (examples if examples is not None else []) + [{'role': 'user', 'content': question}]
    prompt = apply_chat_template(tokenizer, message, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(
        inputs["input_ids"],
        max_length=max_length,
        # length_penalty=-1.0,
        num_beams=2,
        temperature=temperature,
        # top_p=0.9,
        do_sample=False,
        attention_mask=inputs["attention_mask"],
        pad_token_id=tokenizer.eos_token_id,
    )
    input_length = inputs["input_ids"].size(-1)
    outputs = outputs[0, input_length: ]
    outputs_text = tokenizer.decode(outputs, skip_special_tokens=True)
    # for w in ['hypertension', 'hypotension', 'myocardial infarction', 'dyspnea', 'emphysema', 'cyanosis']:
    #     if w in outputs_text.lower():
    #         import ipdb; ipdb.set_trace()
    return outputs_text


def evaluate_pipeline(model_id, questions, answers, save_dir):
    model, tokenizer = load_model_and_tokenizer(model_id=model_id)
    examples = None
    if in_context:
        sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
        in_context_examples = list(itertools.chain(*get_qa_dataset(tokenizer)))
        in_context_questions = [example['content'] for example in in_context_examples]
        in_context_messages = [example['message'] for example in in_context_examples]
        print("Encoding in-context questions...")
        embeddings = sentence_model.encode(in_context_questions, show_progress_bar=True)
    predictions = []
    for question in tqdm(questions, ncols=130, desc="Generation"):
        # Generate model's answer
        # topk
        if in_context:
            question_embeddings = sentence_model.encode(question)
            topk = 5
            topk_indices = np.argsort(np.dot(embeddings, question_embeddings.T))[-topk:][::-1]
            examples = sum([in_context_messages[i] for i in topk_indices], [])
        pred = generate_answer(question, model, tokenizer, examples=examples)
        print(pred)
        predictions.append(pred)
    
    bleu, meteor, rouge, cider = calculate_metrics(predictions, answers)

    if save_dir is not None:
        all_save_json = {}
        for i in range(len(questions)):
            all_save_json[f"Question {i+1}"] = {
                "question": questions[i],
                "answer": answers[i][0],
                "prediction": predictions[i]
            }
        all_save_json["metrics"] = {
            "bleu": {k:v.item() for k,v in bleu.items()},
            "meteor": meteor.item(),
            "rouge": rouge.item(),
            "cider": cider.item(),
        }
        with open(save_dir, 'w') as f:
            json.dump(all_save_json, f, sort_keys=True, indent=4)

    return bleu, meteor, rouge, cider


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_id", type=str, default="meta-llama/Llama-3.1-8B")
    args = parser.parse_args()
    # read data
    with open("eval_data/test.txt", "r") as f:
        content = f.readlines()

    topics = [line.strip().split('\t')[0] for line in content]
    questions = [line.strip().split('\t')[1] for line in content]
    answers = [line.strip().split('\t')[2] for line in content]

    english_questions = [question.split(" (")[0] for question in questions]
    english_questions = [re.sub(r"^\d+\.\s*", "", q) for q in english_questions]  # remove index at the beginning

    english_answers = [answer.strip().split('Spanish:')[0].replace("English: ", "").strip() for answer in answers]
    english_answers = [[answer] for answer in english_answers]

    # # lmsys/vicuna-7b-v1.5
    # # mistralai/Mistral-7B-Instruct-v0.3
    # # BioMistral/BioMistral-7B
    # # Qwen/Qwen2.5-7B-Instruct-1M
    # # Qwen/Qwen2.5-14B-Instruct-1M
    # # meta-llama/Llama-3.1-8B
    # # meta-llama/Llama-3.3-70B-Instruct
    # meta-llama/Llama-3.1-8B-Instruct
    # # deepseek-ai/DeepSeek-R1-Distill-Llama-8B
    # # deepseek-ai/DeepSeek-R1-Distill-Qwen-32B

    # Llama-3.1-8B: ~/project/patientllm/outputs/spiked-piculet/checkpoint-500/
    # vicuna: ~/project/patientllm/outputs/micro-ladybug/checkpoint-500/
    model_id = f"outputs/patientllm/{args.model_id}/huggingface"
    out_path = args.model_id + '.json'
# for model_id in ["meta-llama/Llama-3.1-8B-Instruct"]:
# for model_id in ["meta-llama/Llama-3.1-8B", "BioMistral/BioMistral-7B"]:
# for model_id in ['outputs/wisteria-asp/checkpoint-15800/']:
    # out_path = model_id.replace('/', '-') + ("_incontext" if in_context else "") + ".json"
    evaluate_pipeline(
        model_id, english_questions, english_answers,
        save_dir=os.path.join(f"results/", out_path),
    )

# # load_model_and_tokenizer(
# #     model_id="mistralai/Mistral-7B-Instruct-v0.3"
# # )


