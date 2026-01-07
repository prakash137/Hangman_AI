import torch
from torch.utils.data import DataLoader, random_split
from torch import nn, optim
from config import BATCH_SIZE, LEARNING_RATE, DEVICE, EPOCHS

def collate_fn(batch):
    input_ids = torch.stack([b[0] for b in batch])
    labels = torch.stack([b[1] for b in batch])
    lengths = torch.tensor([b[2] for b in batch])
    mask_pos = torch.tensor([b[4] for b in batch])
    return input_ids, labels, lengths, mask_pos

def train_model(model, dataset, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LEARNING_RATE, device=DEVICE):
    # Split into 80% train / 20% val
    n = len(dataset)
    n_train = int(0.8 * n)
    n_val = n - n_train
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model.to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    for epoch in range(epochs):
        # ---- Training ----
        model.train()
        total_loss, correct, total = 0, 0, 0
        for input_ids, labels, lengths, mask_pos in train_loader:
            input_ids, labels, lengths, mask_pos = input_ids.to(device), labels.to(device), lengths.to(device), mask_pos.to(device)
            opt.zero_grad()
            logits = model(input_ids, lengths, mask_pos)
            loss = loss_fn(logits, labels)
            loss.backward()
            opt.step()
            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        train_loss = total_loss / total
        train_acc = correct / total

        # ---- Validation ----
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for input_ids, labels, lengths, mask_pos in val_loader:
                input_ids, labels, lengths, mask_pos = input_ids.to(device), labels.to(device), lengths.to(device), mask_pos.to(device)
                logits = model(input_ids, lengths, mask_pos)
                loss = loss_fn(logits, labels)
                val_loss += loss.item() * labels.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        val_loss /= val_total
        val_acc = val_correct / val_total

        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, train_acc={train_acc:.3f}, val_loss={val_loss:.4f}, val_acc={val_acc:.3f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_model.pt")
            print(f"  -> Saved new best model (val_acc={val_acc:.3f})")

    return model
