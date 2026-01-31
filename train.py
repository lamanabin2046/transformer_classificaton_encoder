# train.py

import torch
from torch.utils.data import DataLoader
import json

from config import *
from models.classifier import TransformerClassifier
from data.dataset import TextDataset
from data.tokenizer import build_vocab

# ----------------------------
# 1. Training Data
# ----------------------------
texts = [
    "I love NLP",
    "Transformers are amazing",
    "I enjoy learning machine learning",
    "This model works very well",
    "I am happy with the results",
    "Deep learning is fascinating",
    "The classifier performs excellently",
    "I like studying artificial intelligence",
    "This project is very interesting",
    "The training process was successful",

    "I hate bugs in the code",
    "This model performs poorly",
    "I am disappointed with the results",
    "The system is very slow",
    "I do not like this approach",
    "Training failed again",
    "The output is completely wrong",
    "I am unhappy with the performance",
    "This code is confusing",
    "The loss is increasing",

    "I love working with transformers",
    "The attention mechanism is powerful",
    "This implementation is clean",
    "The model converges nicely",
    "I am satisfied with the accuracy",
    "This experiment was successful",
    "I enjoy debugging neural networks",
    "The results look promising",
    "I like this deep learning project",
    "The architecture is well designed",

    "I hate slow training",
    "The model is unstable",
    "This experiment failed badly",
    "I do not understand this output",
    "The predictions are incorrect",
    "I am frustrated with the errors",
    "This approach does not work",
    "The model overfits terribly",
    "The accuracy is very low",
    "I dislike this dataset",

    "Learning NLP is fun",
    "Transformers changed NLP completely",
    "I love building ML projects",
    "The results exceeded my expectations",
    "This system works perfectly",
    "I am excited about this project",
    "The attention scores make sense",
    "The encoder works as expected",
    "I am confident in this model",
    "This experiment is successful",

    "The code crashes frequently",
    "I hate runtime errors",
    "The training is unstable",
    "This model is unreliable",
    "I am unhappy with this experiment",
    "The output does not make sense",
    "I dislike debugging this code",
    "The model failed to learn",
    "This approach is inefficient",
    "The implementation is poor",

    "I love studying data science",
    "Machine learning is exciting",
    "This project helped me learn a lot",
    "The transformer encoder is powerful",
    "I enjoy writing PyTorch code",
    "This solution is elegant",
    "The model generalizes well",
    "I am pleased with the results",
    "This is a great learning experience",
    "The system performs reliably"
]

labels = [
    1,1,1,1,1,1,1,1,1,1,      # 1–10 positive
    0,0,0,0,0,0,0,0,0,0,      # 11–20 negative
    1,1,1,1,1,1,1,1,1,1,      # 21–30 positive
    0,0,0,0,0,0,0,0,0,0,      # 31–40 negative
    1,1,1,1,1,1,1,1,1,1,      # 41–50 positive
    0,0,0,0,0,0,0,0,0,0,      # 51–60 negative
    1,1,1,1,1,1,1,1,1,1,      # 61–70 positive
    0,0,0,0,0,0,0,0,0,0,      # 71–80 negative
    1,1,1,1,1,1,1,1,1,1       # 81–100 positive
]
  # 0 = negative, 1 = positive

# ----------------------------
# 2. Vocabulary (BUILD FROM DATA)
# ----------------------------
vocab = build_vocab(texts)
VOCAB_SIZE = len(vocab)

print("Vocabulary size:", VOCAB_SIZE)

# ----------------------------
# 3. Dataset & DataLoader
# ----------------------------
dataset = TextDataset(texts, labels, vocab, MAX_LEN)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# ----------------------------
# 4. Device
# ----------------------------
device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ----------------------------
# 5. Model
# ----------------------------
model = TransformerClassifier(
    vocab_size=VOCAB_SIZE,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    d_ff=D_FF,
    num_layers=NUM_LAYERS,
    num_classes=NUM_CLASSES,
    max_len=MAX_LEN,
).to(device)

# ----------------------------
# 6. Loss & Optimizer
# ----------------------------
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# ----------------------------
# 7. Training Loop
# ----------------------------
model.train()

for epoch in range(EPOCHS):
    total_loss = 0.0

    for input_ids, targets in loader:
        input_ids = input_ids.to(device)
        targets = targets.to(device)

        # Forward pass
        logits = model(input_ids)

        # Loss
        loss = criterion(logits, targets)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_loss:.4f}")

# ----------------------------
# 8. Save Model & Vocabulary
# ----------------------------
torch.save(model.state_dict(), "model.pth")
print("Model saved to model.pth")

with open("vocab.json", "w") as f:
    json.dump(vocab, f, indent=2)
print("Vocab saved to vocab.json")

print("Training finished ✅")
