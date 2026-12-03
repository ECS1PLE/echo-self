import argparse
import math
from pathlib import Path

import torch

from model import BOS, EOS, PAD, UNK, CharacterTokenizer, CharacterTransformer, ModelConfig, resolve_device


@torch.inference_mode()
def generate(
    model: CharacterTransformer,
    tokenizer: CharacterTokenizer,
    prompt: str,
    max_chars: int,
    temperature: float,
    top_k: int,
) -> str:
    device = next(model.parameters()).device
    context = [BOS, *tokenizer.encode(prompt)]
    generated = []
    for _ in range(max_chars):
        inputs = torch.tensor([context[-model.config.context:]], device=device)
        logits = model(inputs)[0, -1]
        logits[[PAD, BOS, UNK]] = -torch.inf
        values, indices = logits.topk(min(top_k, tokenizer.vocab_size - 3))
        values = values.double()
        probabilities = ((values - values[0]) / temperature).softmax(dim=-1)
        token = indices[torch.multinomial(probabilities, 1)].item()
        if token == EOS:
            break
        context.append(token)
        generated.append(token)
    return prompt + tokenizer.decode(generated)


def main() -> None:
    parser = argparse.ArgumentParser(description="Генерация сообщения или продолжения фразы.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-chars", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    if args.max_chars < 1 or args.top_k < 1:
        parser.error("--max-chars и --top-k должны быть положительными.")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature должна быть конечной и положительной.")
    try:
        device = resolve_device(args.device)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if args.seed is not None:
        torch.manual_seed(args.seed)
    tokenizer = CharacterTokenizer(checkpoint["alphabet"])
    config = {"parameter_bits": 32, **checkpoint["config"]}
    model = CharacterTransformer(ModelConfig(**config))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    print(generate(model, tokenizer, args.prompt, args.max_chars, args.temperature, args.top_k))


if __name__ == "__main__":
    main()
