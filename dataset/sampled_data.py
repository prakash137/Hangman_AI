import random

# Step 1: Read all words from the file
with open("250k.txt", "r", encoding="utf-8") as f:
    words = [line.strip() for line in f if line.strip()]

# Step 2: Randomly select 1000 words (without replacement)
sample_size = 200000
sampled_words = random.sample(words, sample_size)

# Step 3: Save the sampled words to a new file
with open(f"sampled_words_train.txt", "w", encoding="utf-8") as f:
    for word in sampled_words:
        f.write(word + "\n")

print(f"Saved {sample_size} random words from 250k.txt to sampled_words_train.txt")
