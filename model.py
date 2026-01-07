# model.py
"""
Character-level BERT model wrapper.

This file:
- builds a small BertForMaskedLM with a character-level vocabulary (a-z + PAD + MASK)
- provides save/load helpers.

It expects your data vocab to match the following IDs (as used in data.py):
  a -> 0, ..., z -> 25
  PAD_ID = 26
  MASK_ID = 27
so vocab_size = 28.

If you want different BERT sizes, edit config.py (see usage of getattr on config below).
"""

from transformers import BertConfig, BertForMaskedLM
import torch
import os
import config as cfg
from data import PAD_ID, MASK_ID  # ensure these are defined in data.py

# default BERT hyperparams if not present in config.py
DEFAULT = {
    "vocab_size": 28,
    "hidden_size": getattr(cfg, "BERT_HIDDEN_SIZE", getattr(cfg, "HIDDEN_SIZE", 128)),
    "num_hidden_layers": getattr(cfg, "BERT_NUM_LAYERS", 4),
    "num_attention_heads": getattr(cfg, "BERT_NUM_HEADS", 4),
    "intermediate_size": getattr(cfg, "BERT_INTERMEDIATE_SIZE", None),
    "max_position_embeddings": getattr(cfg, "BERT_MAX_POSITIONS", 64),
    "hidden_dropout_prob": getattr(cfg, "BERT_HIDDEN_DROPOUT", 0.1),
    "attention_probs_dropout_prob": getattr(cfg, "BERT_ATTENTION_DROPOUT", 0.1),
}

def build_bert_model(save_dir=None):
    """
    Build a BertForMaskedLM with character-level vocab.

    Returns:
      model: transformers.BertForMaskedLM
    """
    # choose intermediate size if not provided
    if DEFAULT["intermediate_size"] is None:
        DEFAULT["intermediate_size"] = max(4 * DEFAULT["hidden_size"], 4 * DEFAULT["num_attention_heads"])

    config = BertConfig(
        vocab_size=DEFAULT["vocab_size"],
        hidden_size=DEFAULT["hidden_size"],
        num_hidden_layers=DEFAULT["num_hidden_layers"],
        num_attention_heads=DEFAULT["num_attention_heads"],
        intermediate_size=DEFAULT["intermediate_size"],
        max_position_embeddings=DEFAULT["max_position_embeddings"],
        hidden_dropout_prob=DEFAULT["hidden_dropout_prob"],
        attention_probs_dropout_prob=DEFAULT["attention_probs_dropout_prob"],
        # small model; no token_type embeddings required for this task
        type_vocab_size=1,
        pad_token_id=PAD_ID,
    )

    model = BertForMaskedLM(config)
    # set config.mask_token_id so utilities know it (optional)
    model.config.mask_token_id = MASK_ID

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        model.save_pretrained(save_dir)

    return model

def save_model(model, out_dir="best_bert_model"):
    """Save model weights (and config) to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    print(f"Saved model to {out_dir}")

def load_model(from_dir="best_bert_model", device=None):
    """
    Load a saved model directory saved via model.save_pretrained(folder).
    Returns the model moved to `device` (if provided).
    """
    if not os.path.isdir(from_dir):
        raise FileNotFoundError(f"{from_dir} does not exist")
    model = BertForMaskedLM.from_pretrained(from_dir)
    if device:
        model.to(device)
    return model
