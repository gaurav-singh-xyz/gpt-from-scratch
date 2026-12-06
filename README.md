# GPT from Scratch

A GPT-124M model implemented from scratch in PyTorch, following Sebastian Raschka's *Build a Large Language Model (From Scratch)* — Chapter 4 (architecture) and Chapter 5 (pretraining).

## What's here

- `GPT_From_Scratch.py` — the full model: token + positional embeddings, LayerNorm, GELU, feed-forward network, multi-head causal attention, Transformer blocks, and the GPT model class, plus a simple greedy text generator.
- `GPTPretraining.ipynb` — the pretraining notebook: loss calculation, data loader, training loop with evaluation, and sampling with temperature and top-k.

## How to run it

1. Put `the-verdict.txt` (the training text from Raschka's book) in the same folder as the notebook.
2. Run `GPTPretraining.ipynb` top to bottom — it imports the model from `GPT_From_Scratch.py`.

The model is 124M parameters (vocab 50,257, 12 layers, 12 heads, embedding size 768, context length 1024).

## Note

This is a learning project. The model here is trained from scratch on a small text, so its output is not coherent like a pretrained model — the point is the implementation, not the text it generates.
