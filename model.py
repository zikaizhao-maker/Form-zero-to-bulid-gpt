"""Small GPT decoder and autoregressive generation."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

PAD, BOS, EOS = 256, 257, 258
VOCAB_SIZE = 259
IGNORE = -100


def encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def decode(token_ids: list[int]) -> str:
    return bytes(token_id for token_id in token_ids if token_id < 256).decode(
        "utf-8", errors="replace"
    )


@dataclass(frozen=True)
class Config:
    context: int = 96
    width: int = 96
    heads: int = 4
    layers: int = 2
    dropout: float = 0.1
    vocab_size: int = VOCAB_SIZE


class CausalAttention(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        if config.width % config.heads:
            raise ValueError("Embedding width must be divisible by the head count.")
        self.heads = config.heads
        self.head_width = config.width // config.heads
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.output = nn.Linear(config.width, config.width)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.ones(config.context, config.context, dtype=torch.bool).tril(),
            persistent=False,
        )

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (query @ key.transpose(-2, -1)) * self.head_width**-0.5
        scores = scores.masked_fill(~self.causal_mask[:length, :length], float("-inf"))
        weights = self.attention_dropout(scores.softmax(dim=-1))
        combined = (weights @ value).transpose(1, 2).reshape(batch, length, width)
        return self.residual_dropout(self.output(combined))


class DecoderBlock(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        width = config.width
        self.attention_norm = nn.LayerNorm(width)
        self.attention = CausalAttention(config)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.mlp(self.mlp_norm(x))


class GPT(nn.Module):
    def __init__(self, config: Config = Config()):
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(config.vocab_size, config.width)
        self.positions = nn.Embedding(config.context, config.width)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.Sequential(*(DecoderBlock(config) for _ in range(config.layers)))
        self.output_norm = nn.LayerNorm(config.width)
        self.output = nn.Linear(config.width, config.vocab_size, bias=False)
        self.apply(self._initialize)
        self.output.weight = self.tokens.weight

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids, targets=None):
        length = ids.size(1)
        if not 1 <= length <= self.config.context:
            raise ValueError(f"Input length {length} is outside the context window.")
        positions = torch.arange(length, device=ids.device)
        hidden = self.embedding_dropout(self.tokens(ids) + self.positions(positions))
        hidden = self.output_norm(self.blocks(hidden))
        if targets is None:
            return self.output(hidden)
        # Filter masked rows before projecting to the vocabulary. Prompt hidden
        # states remain in the graph through their use in causal attention.
        supervised = targets != IGNORE
        return F.cross_entropy(self.output(hidden[supervised]), targets[supervised])


def load_checkpoint(path, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    model = GPT(Config(**data["config"])).to(device)
    model.load_state_dict(data["model"])
    return model.eval()


@torch.inference_mode()
def generate(model, prefix, max_new_tokens, *, temperature=0.0, top_k=0, seed=0):
    """Generate one continuation. Return byte IDs and whether EOS was produced."""
    if not prefix:
        raise ValueError("Pass at least one input token.")
    if temperature < 0 or max_new_tokens < 1 or not 0 <= top_k <= model.config.vocab_size - 2:
        raise ValueError("Invalid temperature, top-k, or generation length.")
    model.eval()
    device = model.tokens.weight.device
    rng = torch.Generator(device=device).manual_seed(seed)
    history = list(prefix)
    continuation = []
    for _ in range(max_new_tokens):
        ids = torch.tensor([history[-model.config.context:]], device=device)
        logits = model(ids)[0, -1].clone()
        logits[[PAD, BOS]] = -torch.inf
        if temperature == 0:
            token = int(logits.argmax())
        elif top_k:
            values, indices = (logits / temperature).topk(top_k)
            token = int(indices[torch.multinomial(values.softmax(-1), 1, generator=rng)])
        else:
            token = int(torch.multinomial((logits / temperature).softmax(-1), 1, generator=rng))
        if token == EOS:
            return continuation, True
        history.append(token)
        continuation.append(token)
    return continuation, False
