import os

from google import genai
from openai import OpenAI


client_google = OpenAI(
    api_key=os.environ.get("GOOGLE_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

client_openai = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
)

client_claude = OpenAI(
    api_key=os.environ.get("ANTHROPIC_API_KEY"),
    base_url="https://api.anthropic.com/v1/"  # Anthropic's API endpoint
)

client_local = OpenAI(
    base_url="http://localhost:8000/v1",
)


def submit_to_client(model, messages):
    while True:
        try:
            if 'gpt' in model or 'o1' in model or 'o2' in model or 'o3' in model or 'o4' in model:
                response = client_openai.chat.completions.create(model=model, messages=messages).choices[0].message.content
            elif 'gemini' in model:
                response = client_google.chat.completions.create(model=model, messages=messages).choices[0].message.content
            elif 'claude' in model:
                response = client_claude.chat.completions.create(model=model, messages=messages).choices[0].message.content
            else:
                response = client_local.chat.completions.create(model=model, messages=messages).choices[0].message.content
        except Exception as e:
            print(e)
            continue
        break
    return response.strip()