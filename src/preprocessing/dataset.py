from pathlib import Path
from urllib.request import urlretrieve

import torch

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


class CharDataset:
    def __init__(self, text: str, block_size: int, batch_size: int, device: str):
        self.text = text
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device

        data = torch.tensor(self.encode(text), dtype=torch.long)
        n = int(0.9 * len(data))
        self.train_data = data[:n]
        self.val_data = data[n:]

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def get_batch(self, split: str) -> tuple[torch.Tensor, torch.Tensor]:
        source = self.train_data if split == "train" else self.val_data
        ix = torch.randint(len(source) - self.block_size, (self.batch_size,))
        x = torch.stack([source[i : i + self.block_size] for i in ix])
        y = torch.stack([source[i + 1 : i + self.block_size + 1] for i in ix])
        return x.to(self.device), y.to(self.device)


def load_dataset(
    data_path: Path, block_size: int, batch_size: int, device: str
) -> CharDataset:
    data_path = Path(data_path)
    if not data_path.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(TINY_SHAKESPEARE_URL, data_path)
    text = data_path.read_text(encoding="utf-8")
    return CharDataset(text, block_size=block_size, batch_size=batch_size, device=device)
