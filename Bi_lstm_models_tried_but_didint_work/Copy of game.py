import torch
from data import MASK_ID, PAD_ID, ID_TO_LETTER, word_to_ids
from config import MAX_MISSES, DEVICE

def simulate_game(model, word, max_len, max_misses=MAX_MISSES, device=DEVICE):
    word_ids = word_to_ids(word)
    state = [MASK_ID] * len(word_ids)
    guessed = set()
    misses = 0

    while True:
        if all(ch != MASK_ID for ch in state):
            return True, misses
        if misses > max_misses:
            return False, misses

        mask_positions = [i for i, ch in enumerate(state) if ch == MASK_ID]
        scores = torch.zeros(26)

        for pos in mask_positions:
            inp = state + [PAD_ID] * (max_len - len(state))
            inp = torch.tensor([inp]).to(device)
            lengths = torch.tensor([len(word_ids)]).to(device)
            pos_t = torch.tensor([pos]).to(device)
            logits = model(inp, lengths, pos_t)
            scores += torch.softmax(logits, dim=1).squeeze(0).cpu()

        for g in guessed:
            scores[g] = -1
        best = int(scores.argmax())
        guessed.add(best)

        if best in word_ids:
            for i, v in enumerate(word_ids):
                if v == best:
                    state[i] = best
        else:
            misses += 1


def evaluate_games(model, words, max_len, max_misses=MAX_MISSES, device=DEVICE):
    successes, total_misses = 0, 0
    for w in words:
        ok, misses = simulate_game(model, w, max_len, max_misses, device)
        successes += int(ok)
        total_misses += misses
    success_rate = successes / len(words)
    avg_misses = total_misses / len(words)
    return success_rate, avg_misses

