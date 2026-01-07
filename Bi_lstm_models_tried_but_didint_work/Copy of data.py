import torch
from torch.utils.data import Dataset
from config import TRAIN_FILE, TEST_FILE

# letter ids: a=0,...,z=25, PAD=26, MASK=27
LETTER_TO_ID = {chr(ord('a')+i): i for i in range(26)}
ID_TO_LETTER = {i: chr(ord('a')+i) for i in range(26)}
PAD_ID, MASK_ID = 26, 27
VOCAB_SIZE = 28

def word_to_ids(word):
    return [LETTER_TO_ID[c] for c in word]

class MaskedWordDataset(Dataset):
    def __init__(self, words, max_len):
        self.examples = []
        for w in words:
            ids = word_to_ids(w)
            for i in range(len(ids)):
                masked = ids.copy()
                masked[i] = MASK_ID
                label = ids[i]
                pad_len = max_len - len(ids)
                masked += [PAD_ID] * pad_len
                self.examples.append((torch.tensor(masked), torch.tensor(label), len(ids), w, i))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

def load_words(filename):
    with open(filename) as f:
        words = [w.strip().lower() for w in f if w.strip().isalpha()]
    max_len = max(len(w) for w in words)
    return words, max_len
