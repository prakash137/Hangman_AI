# data.py
"""
Dataset creation for character-level BERT Hangman.

- Vocabulary: a=0,...,z=25, PAD=26, MASK=27
- Each example is a word with multiple masked positions (prob MASK_PROB).
- Returns (input_ids, labels):
    input_ids: masked word (with MASK_IDs and PAD_IDs)
    labels: original letters at masked positions, -100 elsewhere
"""

import torch
from torch.utils.data import Dataset
import random
import config as cfg

LETTER_TO_ID = {chr(ord('a')+i): i for i in range(26)}
ID_TO_LETTER = {i: chr(ord('a')+i) for i in range(26)}
PAD_ID, MASK_ID = 26, 27
VOCAB_SIZE = 28

def word_to_ids(word):
    return [LETTER_TO_ID[c] for c in word]

class MaskedWordDataset(Dataset):
    def __init__(self, words, max_len, mask_prob=cfg.MASK_PROB):
        self.examples = []
        for w in words:
            ids = word_to_ids(w)
            labels = [-100] * len(ids)  # default ignore
            masked = ids.copy()
            for i in range(len(ids)):
                if random.random() < mask_prob:
                    masked[i] = MASK_ID
                    labels[i] = ids[i]
            # pad
            pad_len = max_len - len(ids)
            masked += [PAD_ID] * pad_len
            labels += [-100] * pad_len
            self.examples.append((torch.tensor(masked), torch.tensor(labels)))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

def load_words(filename):
    with open(filename) as f:
        words = [w.strip().lower() for w in f if w.strip().isalpha()]
    max_len = max(len(w) for w in words)
    return words, max_len
