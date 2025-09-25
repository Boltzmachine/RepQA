model_ids=(
  "o3-mini"
  "gpt-4o"
  "gpt-4.1"
  "claude-3-5-sonnet-20241022"
  "claude-3-7-sonnet-20250219"
  "gemini-1.5-pro"
  "gemini-2.0-flash"
  "meta-llama-Llama-3.1-8B-Instruct"
  "Qwen-Qwen2.5-7B-Instruct"
  "BioMistral-BioMistral-7B"
  "microsoft-phi-4"
  "mistralai-Mistral-7B-Instruct-v0.3"
  "internlm-internlm3-8b-instruct"
  "google-gemma-3-12b-it"
  "deepseek-ai-DeepSeek-V2-Lite-Chat"
)

for model_id in "${model_ids[@]}"; do
    echo ${model_id}
    python scripts/acc_eval.py results/${model_id}_prompt.json --doc prediction
    echo ""
done