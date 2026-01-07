# # main.py
# """
# Entry point for training and evaluating the character-level BERT Hangman model.

# Steps:
# 1. Load training words from TRAIN_FILE.
# 2. Build dataset with multi-masks.
# 3. Train BERT (or load best saved model).
# 4. Load test words from TEST_FILE.
# 5. Run Hangman simulation on test words.
# """

# import os
# import torch
# from data import load_words, MaskedWordDataset
# from model import build_bert_model, load_model
# from train import train_model
# from game import evaluate_games
# import config as cfg

# def main():
#     # ---- Load training data ----
#     print(f"Loading training words from {cfg.TRAIN_FILE} ...")
#     train_words, max_len_train = load_words(cfg.TRAIN_FILE)
#     train_dataset = MaskedWordDataset(train_words, max_len_train, mask_prob=cfg.MASK_PROB)

#     # ---- Train or load model ----
#     save_dir = "best_bert_model"
#     if os.path.isdir(save_dir):
#         print(f"Found saved model in {save_dir}, loading...")
#         model = load_model(save_dir, device=cfg.DEVICE)
#     else:
#         print("No saved model found, building and training a new one...")
#         model = build_bert_model()
#         model = train_model(model, train_dataset, epochs=cfg.EPOCHS, batch_size=cfg.BATCH_SIZE,
#                             lr=cfg.LEARNING_RATE, device=cfg.DEVICE, save_dir=save_dir)

#     # ---- Load test words ----
#     print(f"\nLoading test words from {cfg.TEST_FILE} ...")
#     test_words, max_len_test = load_words(cfg.TEST_FILE)

#     # unify max_len (so model can handle both train/test lengths)
#     max_len = max(max_len_train, max_len_test)

#     # ---- Evaluate on test set ----
#     print("\nEvaluating model on test set:")
#     success_rate, avg_misses = evaluate_games(model, test_words, max_len, max_misses=cfg.MAX_MISSES, device=cfg.DEVICE)

#     print("\n===== Final Results =====")
#     print(f"Success rate: {success_rate:.3f}")
#     print(f"Average misses: {avg_misses:.3f}")

# if __name__ == "__main__":
#     main()




# main.py
"""
Entry point for training and evaluating the character-level BERT Hangman model
with candidate elimination gameplay.
"""

import os
from data import load_words, MaskedWordDataset, word_to_ids
from model import build_bert_model, load_model
from train import train_model
from game import evaluate_games
import config as cfg

def main():
    # ---- Load training words ----
    print(f"Loading training words from {cfg.TRAIN_FILE} ...")
    train_words, max_len_train = load_words(cfg.TRAIN_FILE)
    train_dataset = MaskedWordDataset(train_words, max_len_train, mask_prob=cfg.MASK_PROB)

    # ---- Build vocab (candidate dictionary) ----
    vocab_ids = [word_to_ids(w) for w in train_words]

    # ---- Train or load model ----
    save_dir = "best_bert_model"
    if os.path.isdir(save_dir):
        print(f"Found saved model in {save_dir}, loading...")
        model = load_model(save_dir, device=cfg.DEVICE)
    else:
        print("No saved model found, building and training a new one...")
        model = build_bert_model()
        model = train_model(model, train_dataset, epochs=cfg.EPOCHS,
                            batch_size=cfg.BATCH_SIZE, lr=cfg.LEARNING_RATE,
                            device=cfg.DEVICE, save_dir=save_dir)

    # ---- Load test words ----
    print(f"\nLoading test words from {cfg.TEST_FILE} ...")
    test_words, max_len_test = load_words(cfg.TEST_FILE)

    # unify max_len (so model can handle both train/test lengths)
    max_len = max(max_len_train, max_len_test)

    # ---- Evaluate on test set ----
    print("\nEvaluating model on test set with candidate elimination:")
    success_rate, avg_misses = evaluate_games(model, test_words, max_len, vocab_ids,
                                              max_misses=cfg.MAX_MISSES, device=cfg.DEVICE)

    print("\n===== Final Results =====")
    print(f"Success rate: {success_rate:.3f}")
    print(f"Average misses: {avg_misses:.3f}")

if __name__ == "__main__":
    main()

