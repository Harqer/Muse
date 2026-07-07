import ray
from transformers import AutoTokenizer

@ray.remote
def test_tokenizer_call(model_name):
    try:
        t = AutoTokenizer.from_pretrained(model_name)
        res = t("test prompt")
        return f"{model_name} OK: {res['input_ids'][:5]}"
    except Exception as e:
        return f"{model_name} ERROR: {type(e).__name__}: {e}"

ray.init(ignore_reinit_error=True)
print(ray.get(test_tokenizer_call.remote("google/gemma-4-12b")))
