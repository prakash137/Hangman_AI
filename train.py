# train.py
"""
Training loop for character-level BERT (MLM).

REQUIREMENTS / EXPECTATIONS on dataset:
- Each dataset item should be a tuple (input_ids, labels) where:
    - input_ids: LongTensor shape (seq_len,) with token ids (0..27) padded with PAD_ID (26)
    - labels: LongTensor shape (seq_len,) where:
        - labels[pos] in {0..25} for positions that are masked (we compute loss there)
        - labels[pos] == -100 for positions we want to ignore (unmasked tokens)
- If your dataset yields dicts, this collate handles some common keys as well.

This train loop:
- Splits dataset into train/val (80/20) if a single dataset is provided;
- Trains using AdamW, computing MLM loss over masked tokens only (HF does this automatically when labels have -100 for ignored tokens);
- Evaluates token-level accuracy on masked tokens (not on all positions);
- Saves best model (by validation masked-token accuracy) to "best_bert_model" (or set in save_dir).
"""

#imports
import torch
from torch.utils.data import DataLoader, random_split
import os
import time
import config as cfg
# import PAD_ID for attention mask creation
from data import PAD_ID

# Optimizer & scheduler imports (new style for recent transformers versions)
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup


def default_collate(batch):
    """
    Collate that accepts:
    - batch items as (input_ids, labels) OR dicts with 'input_ids' and 'labels'
    Returns tensors: input_ids (B, S), labels (B, S), attention_mask (B, S)
    """
    # unify representations
    inputs = []
    labels = []
    for item in batch:
        if isinstance(item, dict):
            inp = item.get("input_ids") or item.get("input")
            lab = item.get("labels")
        else:
            inp, lab = item  # expected tuple
        inputs.append(inp)
        labels.append(lab)
    input_ids = torch.stack(inputs, dim=0)
    labels = torch.stack(labels, dim=0)
    attention_mask = (input_ids != PAD_ID).long()
    return input_ids, labels, attention_mask

def compute_masked_token_accuracy(logits, labels):
    """
    logits: (B, S, V)
    labels: (B, S) with -100 for ignored.
    Returns (correct_masked, total_masked)
    """
    with torch.no_grad():
        preds = logits.argmax(dim=-1)  # (B, S)
        mask = labels != -100
        total_masked = mask.sum().item()
        if total_masked == 0:
            return 0, 0
        correct = ((preds == labels) & mask).sum().item()
        return correct, total_masked

def train_model(model,
                dataset,
                epochs=cfg.EPOCHS,
                batch_size=cfg.BATCH_SIZE,
                lr=cfg.LEARNING_RATE,
                device=cfg.DEVICE,
                save_dir="best_bert_model",
                val_split=0.2,
                warmup_steps=100):
    """
    Train the Hugging Face BertForMaskedLM model on `dataset`.

    dataset: a torch.utils.data.Dataset that yields (input_ids, labels)
    """

    # ---- split dataset into train / val ----
    n = len(dataset)
    n_val = int(n * val_split)
    n_train = n - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=default_collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=default_collate)

    # ---- prepare optimizer & scheduler ----
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=lr)
    total_steps = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    best_val_acc = 0.0
    os.makedirs(save_dir, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        train_loss = 0.0
        train_correct = 0
        train_total_masked = 0

        for step, (input_ids, labels, attention_mask) in enumerate(train_loader, start=1):
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            attention_mask = attention_mask.to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            logits = outputs.logits

            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            train_loss += loss.item() * input_ids.size(0)
            c, tmask = compute_masked_token_accuracy(logits.cpu(), labels.cpu())
            train_correct += c
            train_total_masked += tmask

        # epoch train metrics
        avg_train_loss = train_loss / (n_train if n_train>0 else 1)
        train_token_acc = train_correct / train_total_masked if train_total_masked>0 else 0.0

        # ---- validation ----
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total_masked = 0
        with torch.no_grad():
            for input_ids, labels, attention_mask in val_loader:
                input_ids = input_ids.to(device)
                labels = labels.to(device)
                attention_mask = attention_mask.to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                logits = outputs.logits
                val_loss += loss.item() * input_ids.size(0)
                c, tmask = compute_masked_token_accuracy(logits.cpu(), labels.cpu())
                val_correct += c
                val_total_masked += tmask

        avg_val_loss = val_loss / (n_val if n_val>0 else 1)
        val_masked_acc = val_correct / val_total_masked if val_total_masked>0 else 0.0

        print(f"Epoch {epoch}/{epochs}  train_loss={avg_train_loss:.4f}  train_mask_acc={train_token_acc:.4f}  val_loss={avg_val_loss:.4f}  val_mask_acc={val_masked_acc:.4f}  time={(time.time()-t0):.1f}s")

        # Save best model (by val masked-token accuracy)
        if val_masked_acc > best_val_acc:
            best_val_acc = val_masked_acc
            model.save_pretrained(save_dir)
            print(f"  -> Saved new best model (val_masked_acc={val_masked_acc:.4f}) to {save_dir}")

    return model
