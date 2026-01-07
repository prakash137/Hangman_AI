This is written in a markdown style.

# Hangman AI Project

## 1. Problem description or the GAME description:

This project implements an automated player for the classic Hangman game. In Hangman, the player is given a hidden word and must guess letters one at a time. Correct guesses reveal all occurrences of that letter in the word. Incorrect guesses increase a miss counter. The game is lost after a fixed number of wrong guesses (here, **6**). The goal is to reveal the entire word before reaching the miss limit.

The evaluation metric used in this project is "game-level success rate":
the percentage of words for which the model successfully completes the game.

----------------------------------------------------------------------------------------------

## 2. Initial approaches and limitations

### Frequency-based baseline

The simplest strategy is to guess letters based on global frequency (for example, guessing vowels first).
This approach performs poorly once the game progresses and does not adapt to partial word structure.

### BiLSTM character model

I next implemented a character-level BiLSTM model trained to predict missing letters from partially masked words.
While the BiLSTM learned basic patterns, its performance saturated quickly. Even with large training sets, the game success rate stayed below ~25%.

The main limitation was that the BiLSTM struggled to model longer-range dependencies and complex letter interactions.

----------------------------------------------------------------------------------------------

## 3. Final model: Character-level BERT with game-aware inference

The final system uses a **character-level BERT-style masked language model**, combined with explicit game logic.

### Model

- Vocabulary: `a–z`, plus special tokens for padding and masking.
- Training objective: masked language modeling (MLM), where multiple characters in a word are masked and predicted.
- Architecture: a small Transformer encoder (configurable depth, hidden size, attention heads).
- Training uses **dynamic masking**, so each word is masked differently across epochs.

### Game-time inference

At each guess, we do

1. Candidate elimination: i.e, maintain a set of possible words consistent with the current revealed state and remove candidates that conflict with known letters or contain incorrect guesses.

2. Neural prediction: Use the trained BERT model to estimate probabilities for masked characters.

3. Decision rule: Combine dictionary constraints and model probabilities. Select the letter that minimizes the expected remaining candidate set. This treats Hangman as a sequential decision problem rather than independent letter prediction.

This hybrid approach (symbolic filtering + neural scoring) significantly outperforms purely neural or purely rule-based methods.

----------------------------------------------------------------------------------------------

## 4. Dataset

The dataset is stored in the `dataset/` folder consisting of two files: a trining file: 250,000 words and a testing file: 20,000 words

The training and test sets are **strictly disjoint** to avoid data leakage.
All reported success rates are measured on the held-out test set.

----------------------------------------------------------------------------------------------

## 5. Results

After fixing data leakage and enforcing correct Hangman rules (loss at 6 misses), the final system achieves approximately **50% game success rate** on unseen words.

This result reflects true generalization rather than memorization and can be improved further with larger datasets or more compute.

----------------------------------------------------------------------------------------------

## 6. File structure and description of each subfile in the project:

The project is organized into the following files:

### `config.py`

* Central configuration file.
* Contains:

  * File paths for training and test data
  * Model hyperparameters
  * Training parameters
  * Game parameters (e.g., maximum misses)
* This is the primary file to edit when experimenting.

### `data.py`

* Loads word lists from text files.
* Converts words to character IDs.
* Implements the dataset class with **dynamic masking** for training.

### `model.py`

* Defines the character-level BERT masked language model.
* Handles model initialization, loading, and saving.

### `train.py`

* Training loop for the masked language model.
* Handles batching, optimization, learning-rate scheduling, and validation.
* Saves the best model based on validation masked accuracy.

### `game.py`

* Implements the Hangman game simulation.
* Contains:

  * Candidate filtering logic
  * Letter selection strategy
  * Full game simulation and evaluation
* Produces game-level success statistics.

### `main.py`

* Entry point that ties everything together.
* Loads data, model, and vocabulary.
* Runs evaluation on the test set.
* Prints the final **success percentage**.

---

## 7. How to run the project

The intended execution order is:

1. Edit configuration: Update paths and hyperparameters in `config.py` if needed.

2. Train the model

   ```bash
   python train.py
   ```

   This trains the character-level BERT model and saves the best checkpoint.

3. Evaluate the model

   ```bash
   python main.py
   ```

   This loads the saved model, runs Hangman games on the test set, and prints the success rate.

---

## 8. Summary

This project shows that solving Hangman effectively requires more than letter prediction accuracy.
The key improvements came from:

* Proper train/test separation
* Correct game rule enforcement
* Combining neural language modeling with explicit decision-making logic

The final system treats Hangman as a constrained sequential inference problem, not just a prediction task.
