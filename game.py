# # game.py
# """
# Hangman gameplay using a trained BERT model.

# At each step:
# - Mask all unknown letters in the current state
# - Run the model to get probabilities for each masked position
# - Aggregate probabilities across positions
# - Sample a letter probabilistically (excluding already guessed)
# """

# import torch
# import random
# from data import MASK_ID, PAD_ID, ID_TO_LETTER, word_to_ids
# from config import MAX_MISSES, DEVICE

# def predict_letter_probs(model, state, word_len, max_len, device=DEVICE):
#     """
#     Given current state with MASK_IDs, predict letter distribution.
#     state: list of ints (masked word state)
#     """
#     inp = state + [PAD_ID] * (max_len - word_len)
#     inp = torch.tensor([inp]).to(device)
#     attention_mask = (inp != PAD_ID).long()
#     with torch.no_grad():
#         outputs = model(input_ids=inp, attention_mask=attention_mask)
#         logits = outputs.logits  # (1, seq_len, vocab)
#         probs = torch.softmax(logits, dim=-1).squeeze(0)  # (seq_len, vocab)
#     return probs.cpu()

# def simulate_game(model, word, max_len, max_misses=MAX_MISSES, device=DEVICE):
#     word_ids = word_to_ids(word)
#     state = [MASK_ID] * len(word_ids)
#     guessed = set()
#     misses = 0

#     while True:
#         # solved?
#         if all(ch != MASK_ID for ch in state):
#             return True, misses
#         if misses > max_misses:
#             return False, misses

#         probs = predict_letter_probs(model, state, len(word_ids), max_len, device)
#         scores = torch.zeros(26)

#         # combine probabilities across masked positions
#         for i, ch in enumerate(state):
#             if ch == MASK_ID:
#                 scores += probs[i, :26]

#         # exclude already guessed letters
#         for g in guessed:
#             scores[g] = 0.0

#         # normalize
#         if scores.sum().item() == 0:
#             best = random.choice([i for i in range(26) if i not in guessed])
#         else:
#             scores = scores / scores.sum()
#             # sample probabilistically
#             best = int(torch.multinomial(scores, 1).item())

#         guessed.add(best)

#         # check if guess was correct
#         if best in word_ids:
#             for i, v in enumerate(word_ids):
#                 if v == best:
#                     state[i] = best
#         else:
#             misses += 1

# def evaluate_games(model, words, max_len, max_misses=MAX_MISSES, device=DEVICE):
#     successes, total_misses = 0, 0
#     for w in words:
#         ok, misses = simulate_game(model, w, max_len, max_misses, device)
#         successes += int(ok)
#         total_misses += misses
#         print(f"Word={w}, Success={ok}, Misses={misses}")
#     success_rate = successes / len(words)
#     avg_misses = total_misses / len(words)
#     return success_rate, avg_misses


# game.py
"""
Hangman gameplay using a trained BERT model + candidate elimination.

At each step:
1. Keep only candidate words consistent with the current revealed pattern + guesses.
2. Use BERT to predict probabilities for masked positions.
3. Combine candidate letter frequencies with BERT probabilities.
4. Pick the most likely next guess (excluding already guessed).
"""

import torch
import random
from data import MASK_ID, PAD_ID, ID_TO_LETTER, word_to_ids
from config import MAX_MISSES, DEVICE

def predict_letter_probs(model, state, word_len, max_len, device=DEVICE):
    """
    Given current state with MASK_IDs, predict letter distribution per position.
    Returns tensor of shape (seq_len, vocab_size).
    """
    inp = state + [PAD_ID] * (max_len - word_len)
    inp = torch.tensor([inp]).to(device)
    attention_mask = (inp != PAD_ID).long()
    with torch.no_grad():
        outputs = model(input_ids=inp, attention_mask=attention_mask)
        logits = outputs.logits  # (1, seq_len, vocab)
        probs = torch.softmax(logits, dim=-1).squeeze(0)  # (seq_len, vocab)
    return probs.cpu()

def filter_candidates(candidates, state, guessed):
    """
    Filter words consistent with the current revealed state and guesses.
    - state: list of ints (MASK_ID or letter ids)
    - guessed: set of letter ids already tried
    """
    new_cands = []
    for w in candidates:
        if len(w) != len(state):
            continue
        ok = True
        for i, ch in enumerate(state):
            if ch != MASK_ID:  # revealed letter
                if w[i] != ch:
                    ok = False
                    break
            else:  # unrevealed
                if w[i] in guessed:  # can't contain already-guessed wrong letters
                    ok = False
                    break
        if ok:
            new_cands.append(w)
    return new_cands

def simulate_game(model, word, max_len, vocab, max_misses=MAX_MISSES, device=DEVICE):
    """
    Simulate a single game of Hangman on one word.
    - model: trained BERT model
    - word: string target word
    - vocab: list of candidate words (as id lists)
    Returns (success, misses)
    """
    word_ids = word_to_ids(word)
    state = [MASK_ID] * len(word_ids)
    guessed = set()
    misses = 0
    candidates = vocab[:]  # start with full dictionary

    while True:
        # check for win/lose
        if all(ch != MASK_ID for ch in state):
            return True, misses
        if misses >= max_misses:
            return False, misses

        # step 1: filter candidates
        candidates = filter_candidates(candidates, state, guessed)

        # step 2: get BERT predictions
        probs = predict_letter_probs(model, state, len(word_ids), max_len, device)

        # step 3: hybrid scoring
        scores = torch.zeros(26)

        # frequency from candidates
        for c in candidates:
            for i, ch in enumerate(c):
                if state[i] == MASK_ID:
                    scores[ch] += 1

        # add BERT probabilities
        for i, ch in enumerate(state):
            if ch == MASK_ID:
                scores += probs[i, :26]

        # step 4: pick next guess
        for g in guessed:
            scores[g] = 0.0

        if scores.sum().item() == 0:
            # fallback random guess
            best = random.choice([i for i in range(26) if i not in guessed])
        else:
            best = int(scores.argmax().item())

        guessed.add(best)

        if best in word_ids:
            for i, v in enumerate(word_ids):
                if v == best:
                    state[i] = best
        else:
            misses += 1

def evaluate_games(model, words, max_len, vocab, max_misses=MAX_MISSES, device=DEVICE):
    """
    Evaluate Hangman gameplay on a list of words.
    - vocab: list of candidate words (as id lists)
    Returns (success_rate, avg_misses).
    """
    successes, total_misses = 0, 0
    for w in words:
        ok, misses = simulate_game(model, w, max_len, vocab, max_misses=max_misses, device=device)
        successes += int(ok)
        total_misses += misses
        print(f"Word={w}, Success={ok}, Misses={misses}")
    success_rate = successes / len(words)
    avg_misses = total_misses / len(words)
    return success_rate, avg_misses
