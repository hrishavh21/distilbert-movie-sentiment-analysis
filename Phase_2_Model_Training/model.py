import torch
import torch.nn as nn
from transformers import DistilBertModel

CKPT_DIR = "Phase_2_Model_Training/checkpoints"


def checkpoint_path(pooling):
    return f"{CKPT_DIR}/best_distilbert_{pooling}_imdb_syn.pth"


class SentimentDistilBERT(nn.Module):
    """DistilBERT + (attention or max-pooling) + [CLS] representation."""

    def __init__(self, model_name="distilbert-base-uncased", output_dim=1,
                 dropout=0.3, pooling="attention"):
        super().__init__()
        if pooling not in ("attention", "maxpool"):
            raise ValueError("pooling 'attention' or 'maxpool' expected")
        self.pooling = pooling

        self.distilbert = DistilBertModel.from_pretrained(model_name)
        hidden_dim = self.distilbert.config.hidden_size

        if pooling == "attention":
            self.attn_proj = nn.Linear(hidden_dim, hidden_dim)
            self.attn_score = nn.Linear(hidden_dim, 1, bias=False)

        # [CLS] representation (h) + pooled vector (h) = 2h
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, attention_mask, return_attention=False):
        outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        out = outputs.last_hidden_state  # [B, T, h]

        mask = attention_mask.bool()

        attn = None
        if self.pooling == "attention":
            scores = self.attn_score(torch.tanh(self.attn_proj(out))).squeeze(2)
            scores = scores.masked_fill(~mask, -1e9)
            attn = torch.softmax(scores, dim=1)
            pooled = torch.bmm(attn.unsqueeze(1), out).squeeze(1)
        else:
            pooled = out.masked_fill(~mask.unsqueeze(2), -1e9).max(dim=1).values

        cls_out = out[:, 0, :]
        features = self.dropout(torch.cat((cls_out, pooled), dim=1))
        logits = self.fc(features).squeeze(1)

        if return_attention:
            return logits, attn
        return logits


def load_model(path, device):
    ckpt = torch.load(path, map_location=device)
    model = SentimentDistilBERT(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


if __name__ == "__main__":
    x = torch.randint(100, 1000, (4, 30))
    mask = torch.ones((4, 30), dtype=torch.int64)
    for pooling in ("attention", "maxpool"):
        m = SentimentDistilBERT(pooling=pooling)
        logits, attn = m(x, mask, return_attention=True)
        print(pooling, "->", logits.shape, None if attn is None else attn.shape)
