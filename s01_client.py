
import json
import time
import urllib.request

URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "qwen-lab"

def infer(prompt, max_tokens= 128):

    # 1. 构造请求
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }

    request = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    # 2. 发送请求并计时
    start = time.perf_counter()

    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)

    elapsed = time.perf_counter() - start

    # TODO 1：从 result 中提取生成文本 content
    content  = result["choices"]["message"]["content"]

    # TODO 2：提取 prompt_tokens 和 completion_tokens
    prompt_tokens = result["usage"]["prompt_tokens"]
    completion_tokens = result["usage"]["completion_tokens"]


    # TODO 3：计算 output_rate
    # 并验证输出 token 数量大于 0、不超过 max_tokens
    output_rate = completion_tokens//elapsed 


    print("Response:", content)
    print("Prompt tokens:", prompt_tokens)
    print("Completion tokens:", completion_tokens)
    print("E2E latency:", elapsed, "s")
    print("E2E output rate:", output_rate, "tokens/s")


if __name__ == "__main__":
    infer("请简述GPU中shared memory的作用。")
