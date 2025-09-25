import re
import string


class SafeFormatter(string.Formatter):
    def get_value(self, key, args, kwargs):
        if isinstance(key, str):
            return kwargs.get(key, "{" + key + "}")
        else:
            return super().get_value(key, args, kwargs)

    def parse(self, format_string):
        try:
            return super().parse(format_string)
        except ValueError:
            return [(format_string, None, None, None)]


def safe_format(format_string, *args, **kwargs):
    formatter = SafeFormatter()
    return formatter.format(format_string, *args, **kwargs)

# "stop": [
#                 "### Response",
#                 "\n\n\n\n\n",
#                 "</s>",
#                 "# Input:",
#                 "[INST]",
#                 "### Instruction",
#                 "### Information",
#                 "## Information",
#                 "## Instruction",
#                 "Name:",
#                 "<|eot_id|>",
#                 "<|start_header_id|>",
#                 "<|end_header_id|>",
#             ],

if __name__ == "__main__":
    with open(yaml_path, "r", encoding='utf-8') as pf:
    	prompt = pf.read()

    prompt_formatted = safe_format(prompt, document="testttttt")
    print(prompt_formatted)

    # conversation_regex = re.compile(
    #     f"Conversation that answers the provided question \(be sure that you do not change the questions or answers themselves; AI Assistant will answer the questions, not ask them; the questions and answers provided should be copied word for word, and surrounded by compelling conversation\):\n(.+)",
    #     re.IGNORECASE | re.DOTALL,
    # )
