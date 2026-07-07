import ray
from transformers import AutoTokenizer

@ray.remote
def test_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-12b")
    return tokenizer is None

ray.init()
print("Tokenizer is None:", ray.get(test_ray.remote()))
