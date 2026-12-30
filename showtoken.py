import os

from transformers import AutoTokenizer

model_path = os.environ.get(
    "MODEL_PATH",
    "/home/lenovo/llm-experiments/shared/models/Qwen2.5-0.5B-Instruct",
)

tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

messages = [
    {
        "role": "user",
        "content": "请简述GPU中shared memory的作用。"
    }
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=False
)

print(prompt)

ids = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True
)

print("Token IDs:", ids)
print("Token Count:", len(ids))