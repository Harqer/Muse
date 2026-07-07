import os

with open("create_notebook.py", "r") as f:
    content = f.read()

# Fix in code_4
content = content.replace(
    '        self.tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-12b")\n        if self.tokenizer.pad_token_id is None:\n            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id',
    '        self.tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-12b")\n        if self.tokenizer is not None and getattr(self.tokenizer, "pad_token_id", None) is None:\n            self.tokenizer.pad_token_id = getattr(self.tokenizer, "eos_token_id", 0)'
)

content = content.replace(
    '        if len(tokens) < 256:\n            tokens = torch.nn.functional.pad(tokens, (0, 256 - len(tokens)), value=self.tokenizer.pad_token_id)',
    '        if len(tokens) < 256:\n            pad_val = getattr(self.tokenizer, "pad_token_id", 0) if self.tokenizer is not None else 0\n            if isinstance(pad_val, list): pad_val = pad_val[0]\n            tokens = torch.nn.functional.pad(tokens, (0, 256 - len(tokens)), value=pad_val)'
)

# Fix in code_5
content = content.replace(
    '    tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-12b")\n    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id\n    criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)',
    '    tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-12b")\n    pad_token_id = getattr(tokenizer, "pad_token_id", None) if tokenizer is not None else 0\n    if pad_token_id is None:\n        pad_token_id = getattr(tokenizer, "eos_token_id", 0)\n    if isinstance(pad_token_id, list): pad_token_id = pad_token_id[0]\n    criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)'
)

with open("create_notebook.py", "w") as f:
    f.write(content)
