from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from const import MODEL_EMBEDDING_WIDTH, MODEL_LAYERS, MODEL_PARAMETER_BITS


PAD, BOS, EOS, UNK = range(4)
PARAMETER_DTYPES = {16: torch.bfloat16, 32: torch.float32, 64: torch.float64}


class CharacterTokenizer:
    def __init__(self, alphabet: str):
        self.alphabet = alphabet
        self.token_ids = {char: index for index, char in enumerate(alphabet, start=4)}

    @property
    def vocab_size(self) -> int:
        return len(self.alphabet) + 4

    def encode(self, text: str) -> list[int]:
        return [self.token_ids.get(char, UNK) for char in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join(self.alphabet[token - 4] for token in tokens if token >= 4)


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    context: int = 128
    width: int = MODEL_EMBEDDING_WIDTH
    heads: int = 4
    layers: int = MODEL_LAYERS
    dropout: float = 0.1
    parameter_bits: int = MODEL_PARAMETER_BITS


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.heads = config.heads
        self.dropout = config.dropout
        self.attention_norm = nn.LayerNorm(config.width)
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.attention_out = nn.Linear(config.width, config.width)
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(config.width),
            nn.Linear(config.width, 4 * config.width),
            nn.GELU(),
            nn.Linear(4 * config.width, config.width),
            nn.Dropout(config.dropout),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, length, width = hidden.shape
        qkv = self.qkv(self.attention_norm(hidden))
        qkv = qkv.reshape(batch, length, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind()
        attended = F.scaled_dot_product_attention(
            query, key, value, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch, length, width)
        hidden = hidden + self.attention_out(attended)
        return hidden + self.feed_forward(hidden)


class CharacterTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        dtype = PARAMETER_DTYPES.get(config.parameter_bits)
        if dtype is None:
            raise ValueError("Разрядность параметров модели должна быть 16, 32 или 64.")
        self.config = config
        self.characters = nn.Embedding(config.vocab_size, config.width, padding_idx=PAD)
        self.positions = nn.Embedding(config.context, config.width)
        self.blocks = nn.Sequential(*(TransformerBlock(config) for _ in range(config.layers)))
        self.norm = nn.LayerNorm(config.width)
        self.output = nn.Linear(config.width, config.vocab_size)
        self.to(dtype=dtype)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(tokens.size(1), device=tokens.device)
        hidden = self.characters(tokens) + self.positions(positions)
        return self.output(self.norm(self.blocks(hidden)))

    @torch.no_grad()
    def inherit_weights(self, weights: dict[str, torch.Tensor], source_layers: int) -> None:
        for block in self.blocks[source_layers:]:
            for projection in (block.attention_out, block.feed_forward[3]):
                nn.init.zeros_(projection.weight)
                nn.init.zeros_(projection.bias)

        shared_weights = {
            name: weights.get(name, tensor) for name, tensor in self.state_dict().items()
        }
        self.load_state_dict(shared_weights)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна. Укажите --device cpu или установите сборку с CUDA.")
    return torch.device(requested)
