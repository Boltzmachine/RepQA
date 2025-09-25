from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct", use_fast=False)


ids = [40,   1541,  78191, 128007,    271,     40,   2846,    539,   2771,
           902,   3465,   5457,    499,    527,  22797,    311,    430,   4756,
           459,   6177,   6029,   1934,    323,  37538,   3477,    389,  25689,
           258,   1005,    311,   5471,    281,    770,    566,  14989,    689,
           323,   5552,  93144,  19025,    323,  29528,     13,   3053,    499,
          3493,    810,   2038,    477,   2317,     30, 128009]

import pudb; pu.db
tokenizer.decode(ids, skip_special_tokens=True)