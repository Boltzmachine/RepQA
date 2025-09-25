import sys
import os
from glob import glob
# from vllm import LLM, SamplingParams
import pandas as pd
import numpy as np
from tqdm import tqdm
import json
import re
from openai import OpenAI

from tokencost import calculate_prompt_cost, calculate_completion_cost

client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
)
model = 'gpt-4o-mini'
sys_prompt = "You are a helpful assistant. Given a document relating to health, you are required to generate at least 2 questions and answers from this chunk of document. Make both the generated questions and answers more diverse and varied. Your questions should be phrased as if there is no documen. For example, do not make questions such as \"What is the purpose of the document\". Instead, formulate questions that could stand alone without reference to the original text. Structure your response in Q1:, A1:, etc."

chunk_size = 4000

def main(file_name, stat=False):
    save_path = f'data/train/{os.path.splitext(os.path.basename(file_name))[0]}.json'

    content = open(file_name, 'r').read()
    # Iterate through each batch
    documents = []
    for batch_index, i in enumerate(range(0, len(content), chunk_size)):
        document = content[i:i + chunk_size]
        if len(document) < 2000:
            continue
        documents.append(document)

    if stat:
        return len(documents)
        cost = 0
        for document in tqdm(documents):
            messages = [
                {'role': 'system', 'content': sys_prompt},
                {'role': 'user', 'content': f'Document:\n{document}'}
            ]
            cost += calculate_prompt_cost(messages, model)
        return cost
    if os.path.exists(save_path):
        return

    pattern = r"\d+\.\s+([A-Za-z\-\' ]+)"
    results = []
    for document in tqdm(documents):
        messages = [
            {'role': 'system', 'content': sys_prompt},
            {'role': 'user', 'content': f'Document:\n{document}'}
        ]
        response = client.responses.create(
                    model=model,
                    input=messages
        ).output_text

        qna_pairs = []
        # Extract Q&A pairs using regex
        matches = re.findall(
            r"(Q\d+):\s*(.*?)\s*(A\d+):\s*(.*?)(?=(Q\d+:|$))", 
            response,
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
        results.append({
            "content": document,
            "QnA": qna_pairs
        })

    json.dump(results, open(save_path, 'w'), indent=4)

if __name__ == "__main__":
    files = glob("data/all_txt/*.txt")
    total = 0
    for file in files:
        total += main(file, stat=True)
    print(f"Total documents {total}")
    # exit()
    for file in files:
        print(file)
        main(file)
