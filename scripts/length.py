from transformers import AutoTokenizer
import json
from tqdm import tqdm

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")

results = json.load(open("results/5g7q6g80.json"))
lens = []
for key, res in tqdm(results.items()):
    if "Question" not in key: continue
    lens.append(
        len(tokenizer(res['answer'])['input_ids'])
    )
print("Average length of answers:", sum(lens)/len(lens))

# text = """
# Smoking is not a good idea if you have high blood pressure. It can make your condition worse.
# """
# text = "Vaping has been targeted towards children with vapes having enticing flavors and technological gadgetry. It is importa     nt to restrict access to adults, limit marketing towards children, and ensure there is education and resources available"

# print(len(tokenizer(text)['input_ids']))