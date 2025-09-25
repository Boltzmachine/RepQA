import os
import json
import random
from datasets import Dataset
import torch
from glob import glob

SYS_PROMPT = "You are a helpful agent to answer questions related to health."
SYS_PROMPT2 = "You are a helpful agent to answer questions related to health. Please respond to questions based on credible information and use simple terms (limit medical jargon and 5th grade reading level). Answers should be short (~63 tokens) with simple sentence structure and words should be easy to understand (fewer syllables). Maintain a positive sentiment and conversational tone."
SYS_PROMPT_COT = "You are a helpful agent to answer questions related to health. Please respond to questions based on credible information and use simple terms (limit medical jargon and 5th grade reading level). The final answers (excluding reasoning steps) should be short (~63 tokens) with simple sentence structure and words should be easy to understand (fewer syllables). Begin by thinking through the problem step by step, clearly showing your reasoning. After completing your reasoning, provide your final conclusion, exactly starting with 'Final Answer:'."
SYS_PROMPT_SHORT = "You are a helpful agent to answer questions related to health. Answers should be short (~63 tokens). Maintain a positive sentiment and conversational tone."

def read_all_datasets():
    docs = {}
    dirs = os.listdir("data/pretrain")
    for d in dirs:
        if os.path.isfile(os.path.join("data/pretrain", d)):
            continue
        files = os.listdir(os.path.join("data/pretrain", d))
        if 'Text' in files:
            files = [os.path.join("data/pretrain", d, 'Text', file) for file in os.listdir(os.path.join("data/pretrain", d, 'Text'))]
        else:
            files = [os.path.join("data/pretrain", d, file) for file in files if file.endswith('.txt')]
        for file in files:
            assert file not in docs
            docs[file] = open(file).read()
    return docs

def generator(docs, split):
    def gen():
        for source in split:
            yield {'source': source, 'content': docs[source]}
    return gen

def get_unstructured_dataset():
    docs = read_all_datasets()
    split_path = os.path.join("data/pretrain", "split.json")
    if os.path.exists(split_path):
        split = json.load(open(split_path)) 
    else:
        sources = list(docs.keys())
        random.shuffle(sources)
        train_sources = sources[:int(len(sources)*0.9)]
        val_sources = sources[int(len(sources)*0.9):]
        split = {
            "train": train_sources,
            "val": val_sources
        }
        json.dump(split, open(split_path, 'w'))
    split_by_doc = False
    if split_by_doc:
        return Dataset.from_generator(generator(docs, split['train'])), Dataset.from_generator(generator(docs, split['val']))
    else:
        train_docs = []
        val_docs = []
        for source, content in docs.items():
            lines = content.split('\n')
            train_lines = lines[:int(len(lines)*0.9)]
            val_lines = lines[int(len(lines)*0.9):]
            train_docs.append({'source': source, 'content': '\n'.join(train_lines)})
            val_docs.append({'source': source, 'content': '\n'.join(val_lines)})
        return Dataset.from_list(train_docs), Dataset.from_list(val_docs)

def apply_chat_template(tokenizer, message, **kwargs) -> str:
    if tokenizer.name_or_path == "meta-llama/Llama-3.1-8B-Instruct":
        outputs = tokenizer.apply_chat_template(message, tokenize=False, **kwargs)
        # outputs = outputs.replace("Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n", "")
    elif tokenizer.name_or_path == "Qwen/Qwen2.5-7B-Instruct":
        outputs = tokenizer.apply_chat_template(message, tokenize=False, **kwargs)
    elif tokenizer.name_or_path == "deepseek-ai/DeepSeek-R1-Distill-Llama-8B":
        outputs = tokenizer.apply_chat_template(message, tokenize=False, **kwargs)
    elif tokenizer.name_or_path == "deepseek-ai/DeepSeek-V2-Lite-Chat":
        outputs = tokenizer.apply_chat_template(message, tokenize=False, **kwargs)
    elif tokenizer.name_or_path == "BioMistral/BioMistral-7B":
        sys_message = message[0]
        assert sys_message['role'] == 'system'
        message[1]['content'] = sys_message['content'] + '\n' + message[1]['content']
        outputs = tokenizer.apply_chat_template(message[1:], tokenize=False, **kwargs)
    else:
        raise ValueError(f"Unknown tokenizer: {tokenizer.name_or_path}")
    return outputs
        

def get_qa_dataset(tokenizer):
    raise
    messages = []
    docs = []
    for path in glob("data/qa/*.json"):
        try:
            doc = json.load(open(os.path.join("data/qa", path), 'r'))
            docs.append(doc)
        except:
            print(f"Failed to load {path}")
    for doc in docs:
        for subdoc in doc:
            for qa in subdoc['QnA']:
                qa['Question'] = qa['Question'].strip().strip('*').strip()
                system_prompt = SYS_PROMPT2 if cfg.with_prompt else SYS_PROMPT
                message = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": qa['Question']},
                    {"role": "assistant", "content": qa['Answer']}
                ]
                messages.append(message)
    messages.sort(key=lambda x: x[0]['content'])
    messages = [{"question": message[0]['content'], "content": apply_chat_template(tokenizer, message), "message": message} for message in messages]
    train_messages = messages[:-800]
    val_messages = messages[-800:]
    return Dataset.from_list(train_messages), Dataset.from_list(val_messages)
    

def apply_chat_template_prompt(tokenizer, prompt, **kwargs) -> str:
    raise
    if tokenizer.name_or_path == "meta-llama/Llama-3.1-8B-Instruct":
        default_system_prompt = "You are a helpful assistant."
        return (
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                f"{default_system_prompt}<|eot_id|>" # No newline
                "<|start_header_id|>user<|end_header_id|>\n\n"
                f"{prompt}<|eot_id|>" # No newline
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
            )

def get_grpo_dataset(cfg, tokenizer, source='online', split=True, full=False):
    if cfg.prompt == "none":
        system_prompt = SYS_PROMPT
    elif cfg.prompt == 'basic':
        system_prompt = SYS_PROMPT2
    elif cfg.prompt == "cot":
        system_prompt = SYS_PROMPT_COT
    elif cfg.prompt == "short":
        system_prompt = SYS_PROMPT_SHORT
    else:
        raise
    messages = []
    if source == 'online':
        docs = []
        for path in glob("data/train/*.json"):
            try:
                doc = json.load(open(path, 'r'))
                docs.append(doc)
            except:
                print(f"Failed to load {path}")
        for doc in docs:
            for subdoc in doc:
                for qa in subdoc['QnA']:
                    qa['Question'] = qa['Question'].strip().strip('*').strip()
                    prompt_message = [
                        {'role': 'system', 'content': system_prompt},
                        {'role': 'user', 'content': qa['Question']}
                    ]
                    message = {
                        'question': qa['Question'],
                        'answer': qa['Answer'],
                        'prompt': apply_chat_template(tokenizer, prompt_message, add_generation_prompt=True),
                        'completion': qa['Answer']
                    }
                    messages.append(message)
        if split:
            train_messages = messages[:-200]
            val_messages = messages[-200:]
        else:
            return messages
        return train_messages, val_messages
    elif source == 'human':
        if full:
            assert not split
            question_answers = json.load(open("data/test.json"))
            iterator = []
            for key, question_answer in question_answers.items():
                ind = int(key.replace("Question ", "")) - 1
                assert ind >= 0
                question = question_answer['question']
                answer = question_answer['answer']
                iterator.append((ind, (question, answer)))
        else:                
            import re
            content = open("eval_data/test.txt", "r").readlines()
            topics = [line.strip().split('\t')[0] for line in content]
            questions = [line.strip().split('\t')[1] for line in content]
            answers = [line.strip().split('\t')[2] for line in content]

            english_questions = [question.split(" (")[0] for question in questions]
            english_questions = [re.sub(r"^\d+\.\s*", "", q) for q in english_questions]  # remove index at the beginning

            english_answers = [answer.strip().split('Spanish:')[0].replace("English: ", "").strip() for answer in answers]

            iterator = enumerate(zip(english_questions, english_answers))

        for i, (question, answer) in iterator:
            prompt_message = [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': question}
            ]
            message = {
                'ind': i+1,
                'question': question,
                'answer': answer,
                'prompt': apply_chat_template(tokenizer, prompt_message, add_generation_prompt=True),
                'completion': answer,
            }
            messages.append(message)
        if split:
            train_messages = messages[:-30] * 10
            val_messages = messages[-30:]
            return train_messages, val_messages
        else:
            return messages
    else:
        raise ValueError(f"Unknown source: {source}")


if __name__ == "__main__":
    dataset = get_qa_dataset()
    import ipdb; ipdb.set_trace()
