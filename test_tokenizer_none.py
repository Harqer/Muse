from transformers import AutoTokenizer

t = AutoTokenizer.from_pretrained('google/gemma-4-12b')
t._tokenizer = None

try:
    t("test prompt")
except Exception as e:
    print(f"ERROR TYPE: {type(e)}")
    print(f"ERROR MSG: {e}")
