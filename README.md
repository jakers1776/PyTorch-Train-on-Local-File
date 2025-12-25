# Local Document Language Model (PyTorch)

Train a small **local** character-level language model on **one document** (`.txt`, `.docx`, or `.pdf`) using **pure PyTorch**.

> Note: This is **not** a pretrained LLM fine-tune. It trains a tiny Transformer from scratch on your document text.

## Features
- Input: `.txt`, `.docx`, `.pdf`
- Text extraction:
  - `.docx` via `python-docx`
  - `.pdf` via `pypdf`
- Model: tiny causal Transformer LM (character-level)
- Saves best checkpoint (`.pt`)
- Optional text generation after training

---

## Install

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
