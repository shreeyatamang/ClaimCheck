import torch
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from load_data import load_cases
from search import find_evidence

NAME = "cross-encoder/nli-deberta-v3-small"
tokenizer = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSequenceClassification.from_pretrained(NAME).float().to("cuda")
ids = {
    "supported": model.config.label2id["entailment"],
    "contradicted": model.config.label2id["contradiction"],
    "not_found": model.config.label2id["neutral"],
}


def prepare(split):
    rows = []
    for c in load_cases(split):
        top = sorted(find_evidence(c["claim"], c["sentences"], k=10))
        text = " ".join(c["sentences"][i] for i in top)
        rows.append((text, c["claim"], ids[c["label"]]))
    return rows


def collate(batch):
    texts, claims, labels = zip(*batch)
    x = tokenizer(list(texts), list(claims), truncation="only_first",
                  max_length=512, padding=True, return_tensors="pt")
    x["labels"] = torch.tensor(labels)
    return x.to("cuda")


train = DataLoader(prepare("train"), batch_size=8, shuffle=True, collate_fn=collate)
dev = DataLoader(prepare("dev"), batch_size=16, collate_fn=collate)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
best = 0

for epoch in range(3):
    model.train()
    for batch in tqdm(train):
        model(**batch).loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    model.eval()
    true, pred = [], []
    with torch.no_grad():
        for batch in dev:
            true += batch["labels"].tolist()
            pred += model(**batch).logits.argmax(dim=1).tolist()

    print(classification_report(true, pred, zero_division=0,
                                target_names=[model.config.id2label[i] for i in range(3)]))
    score = f1_score(true, pred, average="macro")
    if score > best:
        best = score
        model.save_pretrained("model")
        tokenizer.save_pretrained("model")