Transformer Encoder Text Classification (From Scratch)

This project implements a Transformer Encoder–based text classifier from scratch using PyTorch, without relying on high-level libraries such as HuggingFace Transformers.
The goal is to understand and demonstrate the complete training and evaluation pipeline, including vocabulary building, embeddings, multi-head self-attention, encoder stacking, CLS-based classification, and evaluation using confusion matrix.

Features

✅ Transformer Encoder only architecture

✅ Multi-Head Self-Attention implemented from scratch

✅ Positional Embeddings

✅ CLS-token–based sentence classification

✅ Dynamic vocabulary built from data

✅ Training on GPU / CPU

✅ Model and vocabulary persistence

✅ Evaluation with confusion matrix & classification report

✅ Clean, modular project structure

📂 Project Structure
transformer_text_classifier/
│
├── train.py              # Training script
├── evaluate.py           # Evaluation & confusion matrix
├── config.py             # Hyperparameters
├── README.md
├── requirements.txt
│
├── data/
│   ├── dataset.py        # Dataset & encoding logic
│   ├── tokenizer.py     # Tokenizer & vocab builder
│   └── __init__.py
│
├── models/
│   ├── embeddings.py    # Token + positional embeddings
│   ├── attention.py     # Multi-head self-attention
│   ├── encoder.py       # Encoder layer & encoder stack
│   ├── classifier.py    # CLS-based classifier
│   └── __init__.py
│
├── model.pth             # Saved trained model (after training)
└── vocab.json            # Saved vocabulary (after training)

⚙️ Requirements

Install dependencies using:

pip install torch scikit-learn matplotlib


Or add them to requirements.txt:

torch
scikit-learn
matplotlib

🏗️ Model Architecture

Pipeline:

Input Text
 → Tokenization
 → Token Embedding + Positional Embedding
 → Transformer Encoder Layer × N
 → CLS Token Representation
 → Linear Classification Head
 → Logits


Key Components:

Multi-Head Self-Attention

Feed-Forward Network

Residual Connections

Layer Normalization

Training

Run the training script:

python train.py


During training:

Vocabulary is built dynamically from training data

Training loss is printed per epoch

Model is saved as model.pth

Vocabulary is saved as vocab.json

Training loss curve can be plotted

📈 Evaluation

Run evaluation:

python evaluate.py


Evaluation outputs:

Confusion Matrix

Precision, Recall, F1-score

Accuracy

This ensures the same vocabulary and model parameters are reused correctly.

📊 Metrics Used

CrossEntropy Loss (training)

Confusion Matrix

Precision / Recall / F1-score

Accuracy

🎯 Dataset

The project currently uses a manually created sentiment dataset (100 sentences) for demonstration:

1 → Positive sentiment

0 → Negative sentiment

The pipeline can be easily extended to:

Larger datasets

CSV/JSON datasets

Nepali or multilingual text

SentencePiece / BPE tokenization

Learning Outcomes

This project demonstrates:

How Transformers work internally

How CLS token aggregates sentence-level meaning

How encoder outputs are used for classification

Proper ML project structure and reproducibility

Importance of vocabulary–embedding alignment

🔮 Future Improvements

Add attention mask for [PAD] tokens

Train/validation/test split

Accuracy and validation loss curves

Early stopping

SentencePiece tokenizer

Nepali sentiment classification

Model checkpointing

📚 Academic / Viva Note

This implementation is designed for educational and research purposes to clearly demonstrate the internal working of Transformer encoders and their application to text classification tasks.

👤 Author

Nabin Gangtan Lama
MSc Data Science & Artificial Intelligence
Asian Institute of Technology (AIT)

⭐ Acknowledgement

Inspired by the original “Attention Is All You Need” paper and PyTorch educational implementations.
