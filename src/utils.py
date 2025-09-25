import re
from copy import deepcopy

def post_cot(text, leader="Final Answer:"):
    if leader not in text:
        print("cannot find final answer!")
        return text
    try:
        match = re.search(r'Final Answer[:\s]*(.*)', text, re.IGNORECASE | re.DOTALL)
        text = match.group(1).strip()
    except:
        print('other errors')
    return text

        
