import torch.nn as nn
from data import VOCAB_SIZE, PAD_ID
from config import EMB_DIM, HIDDEN_SIZE

class BiLSTMClassifier(nn.Module):
    def __init__(self, emb_dim=EMB_DIM, hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, emb_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(emb_dim, hidden_size, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size*2, 26)  # predict one of 26 letters

    def forward(self, input_ids, lengths, mask_pos):
        emb = self.embedding(input_ids)
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        idx = mask_pos.view(-1, 1, 1).expand(-1, 1, out.size(2))
        gathered = out.gather(1, idx).squeeze(1)
        return self.fc(gathered)
