import os
import re
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import DistilBertTokenizerFast


MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 400
BATCH_SIZE = 16
VAL_SPLIT = 0.1
SYN_VAL_SPLIT = 0.1
SYN_TEST_SPLIT = 0.1
SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SYNTHETIC_CSV_PATH = os.path.join(BASE_DIR, "imdb_synthetic_edge_cases_shuffled.csv")


def normalize(text):
    text = text.replace("’", "'").replace("`", "'")
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"-lrb-|-rrb-", " ", text)
    text = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", text)
    return text


def load_tokenizer():
    return DistilBertTokenizerFast.from_pretrained(MODEL_NAME)


def encode_text(text, tokenizer):
    cleaned = normalize(text)
    encoded = tokenizer(
        cleaned,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"][0]
    attention_mask = encoded["attention_mask"][0]
    tokens = tokenizer.convert_ids_to_tokens(input_ids.tolist())
    return tokens, input_ids, attention_mask


def _to_list(ds, text_col):
    return [{"text": t, "label": int(l)} for t, l in zip(ds[text_col], ds["label"])]


def _load_synthetic_splits():
    csv_path = SYNTHETIC_CSV_PATH if os.path.exists(SYNTHETIC_CSV_PATH) else "imdb_synthetic_edge_cases_shuffled.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Synthetic dataset not found at {SYNTHETIC_CSV_PATH} or ./imdb_synthetic_edge_cases_shuffled.csv"
        )
    df = pd.read_csv(csv_path).dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)

    train_val_df, test_df = train_test_split(
        df, test_size=SYN_TEST_SPLIT, random_state=SEED, stratify=df["label"]
    )
    rel_val_size = SYN_VAL_SPLIT / (1.0 - SYN_TEST_SPLIT)
    train_df, val_df = train_test_split(
        train_val_df, test_size=rel_val_size, random_state=SEED, stratify=train_val_df["label"]
    )

    syn_train = [{"text": t, "label": int(l)} for t, l in zip(train_df["text"], train_df["label"])]
    syn_val = [{"text": t, "label": int(l)} for t, l in zip(val_df["text"], val_df["label"])]
    syn_test = [{"text": t, "label": int(l)} for t, l in zip(test_df["text"], test_df["label"])]
    return syn_train, syn_val, syn_test


def get_splits():
    from datasets import load_dataset
    imdb = load_dataset("stanfordnlp/imdb")

    imdb_split = imdb['train'].train_test_split(test_size=VAL_SPLIT, seed=SEED)
    imdb_train = _to_list(imdb_split['train'], 'text')
    imdb_val = _to_list(imdb_split['test'], 'text')
    imdb_test = _to_list(imdb['test'], 'text')

    syn_train, syn_val, syn_test = _load_synthetic_splits()

    return {
        "train": imdb_train + syn_train,
        "val": imdb_val + syn_val,
        "imdb_test": imdb_test,
        "synthetic_test": syn_test,
    }


def get_dataloaders():
    print("Loading datasets (IMDB + Synthetic IMDB)...")
    splits = get_splits()
    tokenizer = load_tokenizer()

    def collate_batch(batch):
        texts = [normalize(item['text']) for item in batch]
        labels = [item['label'] for item in batch]
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        return (
            encoded["input_ids"].to(DEVICE),
            encoded["attention_mask"].to(DEVICE),
            torch.tensor(labels, dtype=torch.float32).to(DEVICE),
        )

    def make(name, shuffle):
        return DataLoader(splits[name], batch_size=BATCH_SIZE, shuffle=shuffle, collate_fn=collate_batch)

    print(
        f"Tokenizer: {MODEL_NAME} | Train: {len(splits['train'])} | Val: {len(splits['val'])} | "
        f"IMDB test: {len(splits['imdb_test'])} | Synthetic test: {len(splits['synthetic_test'])}"
    )

    return (
        make("train", True),
        make("val", False),
        make("imdb_test", False),
        make("synthetic_test", False),
        tokenizer,
    )


if __name__ == "__main__":
    tr, va, imdb_te, syn_te, tokenizer = get_dataloaders()
    input_ids, attention_mask, labels = next(iter(tr))
    print("Input IDs batch:", input_ids.shape, "| Attention mask:", attention_mask.shape, "| Labels:", labels.shape)
    print("Phase 1 Preprocessing completed successfully!")
