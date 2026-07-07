import traceback
from transformers import AutoTokenizer
try:
    tok = AutoTokenizer.from_pretrained("google/gemma-4-12b")
    print("Type of tok:", type(tok))
except Exception as e:
    print("Exception!")
    traceback.print_exc()
