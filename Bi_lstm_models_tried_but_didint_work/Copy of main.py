from data import load_words, MaskedWordDataset
from model import BiLSTMClassifier
from train import train_model
from game import simulate_game, evaluate_games
from config import TRAIN_FILE, TEST_FILE, EPOCHS, MAX_MISSES

def main():
    # ---- Load training words ----
    train_words, max_len_train = load_words(TRAIN_FILE)
    train_dataset = MaskedWordDataset(train_words, max_len_train)

    # ---- Train model ----
    model = BiLSTMClassifier()
    model = train_model(model, train_dataset, epochs=EPOCHS)

    # ---- Load test words ----
    test_words, max_len_test = load_words(TEST_FILE)
    max_len = max(max_len_train, max_len_test)

    # ---- Evaluate on test set ----
    success_rate, avg_misses = evaluate_games(model, test_words, max_len, max_misses=MAX_MISSES)
    print(f"\nFinal test results:")
    print(f"Success rate = {success_rate:.3f}")
    print(f"Average misses = {avg_misses:.3f}")

    # ---- Print each test word result ----
    for w in test_words:
        ok, misses = simulate_game(model, w, max_len, max_misses=MAX_MISSES)
        print(f"Word={w}, Success={ok}, Misses={misses}")

if __name__=="__main__":
    main()
