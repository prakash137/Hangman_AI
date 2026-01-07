# Files
TRAIN_FILE = "dataset/sampled_words_train.txt"
TEST_FILE = "dataset/sampled_words_test.txt"

# Training parameters
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 1e-4      # smaller lr works better for BERT/AdamW
DEVICE = "cuda"           # or "cpu"

# Model parameters (BERT)
BERT_HIDDEN_SIZE = 512  # 128 was the previous value
BERT_NUM_LAYERS = 6     # was 4
BERT_NUM_HEADS = 4
BERT_MAX_POSITIONS = 40   # max word length supported
BERT_HIDDEN_DROPOUT = 0.1
BERT_ATTENTION_DROPOUT = 0.1
MASK_PROB = 0.2           # was 0.3 earlier, # fraction of characters masked during training

# Game parameters
MAX_MISSES = 6
