import os

with open("create_notebook.py", "r") as f:
    content = f.read()

# Replace the tokens assignment in __getitem__
old_code = """        tokens = self.tokenizer(
            formatted_prompt,
            truncation=True,
            max_length=256,
            return_tensors="pt"
        )["input_ids"][0]
        
        if len(tokens) < 256:
            pad_val = getattr(self.tokenizer, "pad_token_id", 0) if self.tokenizer is not None else 0
            if isinstance(pad_val, list): pad_val = pad_val[0]
            tokens = torch.nn.functional.pad(tokens, (0, 256 - len(tokens)), value=pad_val)"""

new_code = """        if self.tokenizer is not None:
            tokens = self.tokenizer(
                formatted_prompt,
                truncation=True,
                max_length=256,
                return_tensors="pt"
            )["input_ids"][0]
            
            if len(tokens) < 256:
                pad_val = getattr(self.tokenizer, "pad_token_id", 0) if self.tokenizer is not None else 0
                if isinstance(pad_val, list): pad_val = pad_val[0]
                tokens = torch.nn.functional.pad(tokens, (0, 256 - len(tokens)), value=pad_val)
        else:
            # Fallback for mocked tokenizer that returns None
            tokens = torch.zeros(256, dtype=torch.long)"""

content = content.replace(old_code, new_code)

with open("create_notebook.py", "w") as f:
    f.write(content)
