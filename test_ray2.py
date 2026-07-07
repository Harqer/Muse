import ray
from transformers import AutoTokenizer

@ray.remote
def test_tokenizer(model_name):
    try:
        t = AutoTokenizer.from_pretrained(model_name)
        pad = t.pad_token
        eos = t.eos_token
        return f"{model_name} OK: pad={pad}, eos={eos}"
    except Exception as e:
        return f"{model_name} ERROR: {type(e).__name__}: {e}"

ray.init()
print(ray.get(test_tokenizer.remote("google/gemma-4-12b")))
print(ray.get(test_tokenizer.remote("Qwen/Qwen2.5-7B")))
