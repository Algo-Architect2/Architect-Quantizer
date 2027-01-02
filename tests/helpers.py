"""Shared fixtures for the tests: a tiny causal LM built offline, no download."""

from __future__ import annotations

from pathlib import Path

VOCAB = {
    "<pad>": 0,
    "<unk>": 1,
    "<eos>": 2,
    "<bos>": 3,
    "hello": 4,
    "world": 5,
    "the": 6,
    "quick": 7,
    "brown": 8,
    "fox": 9,
    "is": 10,
    "a": 11,
    "test": 12,
}


def build_tiny_model(directory: Path) -> Path:
    """Write a two-layer Llama model and a word-level tokenizer into `directory`."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    backend = Tokenizer(models.WordLevel(vocab=VOCAB, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        unk_token="<unk>",
    )
    tokenizer.save_pretrained(str(directory))

    config = LlamaConfig(
        vocab_size=len(VOCAB),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        pad_token_id=VOCAB["<pad>"],
        eos_token_id=VOCAB["<eos>"],
        bos_token_id=VOCAB["<bos>"],
    )
    LlamaForCausalLM(config).save_pretrained(str(directory))
    return directory
