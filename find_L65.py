import json

with open("Muse_Gemma4_Colab.ipynb", "r") as f:
    nb = json.load(f)

for i, cell in enumerate(nb["cells"]):
    source = "".join(cell["source"]).split("\n")
    if len(source) >= 65:
        print(f"Cell {i+1} Line 65: {source[64]}")

