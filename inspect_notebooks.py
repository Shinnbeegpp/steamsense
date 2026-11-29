
import json

files = [
    "notebooks/03_data_preprocessing.ipynb",
    "notebooks/04_model_training.ipynb"
]

keywords = [
    "AutoTokenizer",
    "max_length",
    "padding",
    "truncation",
    "save_pretrained",
    "TrainingArguments"
]

for file_path in files:
    print(f"\n========== {file_path} ==========")

    with open(file_path, "r", encoding="utf-8") as file:
        notebook = json.load(file)

    for index, cell in enumerate(notebook["cells"]):
        source = "".join(cell.get("source", []))

        if cell["cell_type"] == "code":
            if any(keyword.lower() in source.lower() for keyword in keywords):
                print(f"\n--- CELL {index} ---")
                print(source)
