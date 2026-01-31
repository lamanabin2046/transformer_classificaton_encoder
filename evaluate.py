# evaluate.py

import torch
import json
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report

from config import *
from models.classifier import TransformerClassifier
from data.dataset import TextDataset

# ----------------------------
# 1. Load evaluation data
# ----------------------------
texts = [
    "I love NLP",
    "Transformers are powerful",
    "I hate bugs",
    "I love transformers",
]
labels = [1, 1, 0, 1]

# ----------------------------
# 2. Load vocabulary (IMPORTANT)
# ----------------------------
with open("vocab.json") as f:
    vocab = json.load(f)

VOCAB_SIZE = len(vocab)

# ----------------------------
# 3. Dataset & DataLoader
# ----------------------------
dataset = TextDataset(texts, labels, vocab, MAX_LEN)
loader = DataLoader(dataset, batch_size=1, shuffle=False)

# ----------------------------
# 4. Load model
# ----------------------------
device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

model = TransformerClassifier(
    vocab_size=VOCAB_SIZE,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    d_ff=D_FF,
    num_layers=NUM_LAYERS,
    num_classes=NUM_CLASSES,
    max_len=MAX_LEN,
).to(device)

model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

# ----------------------------
# 5. Evaluation
# ----------------------------
y_true = []
y_pred = []

with torch.no_grad():
    for input_ids, targets in loader:
        input_ids = input_ids.to(device)
        targets = targets.to(device)

        logits = model(input_ids)
        preds = torch.argmax(logits, dim=1)

        y_true.append(targets.item())
        y_pred.append(preds.item())

# ----------------------------
# 6. Results
# ----------------------------
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred, digits=4))
