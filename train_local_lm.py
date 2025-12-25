import argparse
import os
import re
import math
import time
from dataclasses import dataclass
from typing import Dict, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---------- File loaders ----------

def load_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def load_docx(path: str) -> str:
    try:
        import docx  # python-docx
    except ImportError as e:
        raise RuntimeError("Missing dependency: python-docx. Install with: pip install python-docx") from e
    d = docx.Document(path)
    parts = [p.text for p in d.paragraphs]
    return "\n".join(parts)

def load_pdf(path: str) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise RuntimeError("Missing dependency: pypdf. Install with: pip install pypdf") from e
    reader = PdfReader(path)
    out = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        out.append(txt)
    return "\n".join(out)

def read_any(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt":
        return load_txt(path)
    if ext == ".docx":
        return load_docx(path)
    if ext == ".pdf":
        return load_pdf(path)
    raise ValueError(f"Unsupported file extension: {ext}. Use .txt, .docx, or .pdf")

def clean_text(s: str) -> str:
    # Mild cleanup; keep it conservative so we don't destroy your data.
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


# ---------- Dataset (character-level) ----------

class CharDataset(Dataset):
    def __init__(self, data_ids: torch.Tensor, block_size: int):
        super().__init__()
        self.data = data_ids
        self.block = block_size

    def __len__(self) -> int:
        return max(0, self.data.numel() - self.block - 1)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.data[idx : idx + self.block]
        y = self.data[idx + 1 : idx + self.block + 1]
        return x, y


# ---------- Model: tiny Transformer LM ----------

class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head

        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.drop = nn.Dropout(dropout)

        self.register_buffer("mask", None, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()

        qkv = self.qkv(x)  # (B,T,3C)
        q, k, v = qkv.split(C, dim=2)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B,nh,T,hd)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B,nh,T,T)

        # build/update causal mask lazily for current T
        if self.mask is None or self.mask.size(-1) < T:
            m = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
            self.mask = m

        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.drop(att)

        y = att @ v  # (B,nh,T,hd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # (B,T,C)
        y = self.drop(self.proj(y))
        return y


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyTransformerLM(nn.Module):
    def __init__(self, vocab_size: int, block_size: int, n_layer: int, n_head: int, n_embd: int, dropout: float):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(n_embd, n_head, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError(f"Sequence length {T} > block_size {self.block_size}")

        pos = torch.arange(0, T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)
        for b in self.blocks:
            x = b(x)
        x = self.ln_f(x)
        logits = self.head(x)  # (B,T,V)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int = 0) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)

            if top_k and top_k > 0:
                v, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


# ---------- Train / eval ----------

@dataclass
class Vocab:
    stoi: Dict[str, int]
    itos: List[str]

    def encode(self, s: str) -> List[int]:
        return [self.stoi[ch] for ch in s if ch in self.stoi]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.itos[i] for i in ids)

def build_vocab(text: str, max_vocab: int = 256) -> Vocab:
    # char vocab; keep most frequent chars if you want to cap it.
    freqs: Dict[str, int] = {}
    for ch in text:
        freqs[ch] = freqs.get(ch, 0) + 1
    items = sorted(freqs.items(), key=lambda kv: kv[1], reverse=True)
    chars = [ch for ch, _ in items[:max_vocab]]
    if "\0" not in chars:
        chars.append("\0")  # pad/unk fallback if needed
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = chars
    return Vocab(stoi=stoi, itos=itos)

def ids_from_text(text: str, vocab: Vocab) -> torch.Tensor:
    unk = vocab.stoi.get("\0", 0)
    ids = [vocab.stoi.get(ch, unk) for ch in text]
    return torch.tensor(ids, dtype=torch.long)

def split_train_val(data_ids: torch.Tensor, val_frac: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    n = data_ids.numel()
    n_val = int(n * val_frac)
    if n_val < 1:
        return data_ids, data_ids[:0]
    return data_ids[:-n_val], data_ids[-n_val:]

@torch.no_grad()
def estimate_loss(model, loader, device, max_batches: int = 50) -> float:
    model.eval()
    losses = []
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(sum(losses) / max(1, len(losses)))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=str, required=True, help="Path to .txt, .docx, or .pdf")
    p.add_argument("--out", type=str, default="checkpoint.pt")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--n_embd", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--max_vocab", type=int, default=256)
    p.add_argument("--generate_prompt", type=str, default="")
    p.add_argument("--gen_tokens", type=int, default=400)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top_k", type=int, default=50)
    args = p.parse_args()

    raw = read_any(args.file)
    text = clean_text(raw)

    if len(text) < args.block_size * 2:
        raise RuntimeError(
            f"Not enough text after extraction ({len(text)} chars). "
            f"Need at least ~{args.block_size*2} chars. Provide a larger file."
        )

    vocab = build_vocab(text, max_vocab=args.max_vocab)
    data_ids = ids_from_text(text, vocab)
    train_ids, val_ids = split_train_val(data_ids, val_frac=args.val_frac)

    train_ds = CharDataset(train_ids, args.block_size)
    val_ds = CharDataset(val_ids, args.block_size) if val_ids.numel() > args.block_size + 2 else None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=True, num_workers=0) if val_ds else None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Text chars: {len(text)} | Vocab size: {len(vocab.itos)} | Train sequences: {len(train_ds)}")

    model = TinyTransformerLM(
        vocab_size=len(vocab.itos),
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * args.epochs
    print(f"Training: epochs={args.epochs}, steps/epoch={steps_per_epoch}, total_steps={total_steps}")

    best_val = float("inf")
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        for step, (x, y) in enumerate(train_loader, start=1):
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % 100 == 0 or step == steps_per_epoch:
                msg = f"epoch {epoch}/{args.epochs} step {step}/{steps_per_epoch} loss {loss.item():.4f}"
                if val_loader:
                    v = estimate_loss(model, val_loader, device, max_batches=25)
                    msg += f" val {v:.4f}"
                print(msg)

        # end-of-epoch eval + save
        val_loss = estimate_loss(model, val_loader, device, max_batches=50) if val_loader else float("nan")
        if val_loader and val_loss < best_val:
            best_val = val_loss
            ckpt = {
                "model_state": model.state_dict(),
                "vocab_itos": vocab.itos,
                "block_size": args.block_size,
                "config": {
                    "n_layer": args.n_layer,
                    "n_head": args.n_head,
                    "n_embd": args.n_embd,
                    "dropout": args.dropout,
                },
            }
            torch.save(ckpt, args.out)
            print(f"Saved best checkpoint to {args.out} (val {best_val:.4f})")

    print(f"Done in {time.time()-start:.1f}s")

    # Optional generation after training
    prompt = args.generate_prompt.strip()
    if prompt:
        model.eval()
        prompt_ids = torch.tensor([vocab.encode(prompt)], dtype=torch.long).to(device)
        out_ids = model.generate(prompt_ids, max_new_tokens=args.gen_tokens, temperature=args.temperature, top_k=args.top_k)
        print("\n--- GENERATED ---")
        print(vocab.decode(out_ids[0].tolist()))

if __name__ == "__main__":
    main()
