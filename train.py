import argparse
import json
import math
import random
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from model import BOS, EOS, PAD, CharacterTokenizer, CharacterTransformer, ModelConfig, resolve_device


def load_messages(path: Path) -> list[str]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError('Ожидается JSON-массив объектов с полем "text".')
    messages = {}
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict) or not isinstance(record.get("text"), str):
            raise ValueError(f'Запись {index} должна содержать строковое поле "text".')
        text = record["text"]
        if text.strip():
            messages[text] = None
    if len(messages) < 2:
        raise ValueError("Нужно минимум два разных непустых сообщения.")
    return list(messages)


class MessageWindows(Dataset):
    def __init__(self, messages: list[str], tokenizer: CharacterTokenizer, context: int):
        self.tokenizer = tokenizer
        self.context = context
        self.windows = [
            (text, start)
            for text in messages
            for start in range(0, len(text) + 1, context)
        ]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> torch.Tensor:
        text, start = self.windows[index]
        end = start + self.context
        tokens = self.tokenizer.encode(text[max(0, start - 1):end])
        if start == 0:
            tokens.insert(0, BOS)
        if end > len(text):
            tokens.append(EOS)
        return torch.tensor(tokens, dtype=torch.long)


def collate_windows(windows: list[torch.Tensor]) -> torch.Tensor:
    return pad_sequence(windows, batch_first=True, padding_value=PAD)


def run_epoch(
    model: CharacterTransformer,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")
    loss_sum = 0.0
    token_sum = 0
    with torch.set_grad_enabled(training):
        for batch in islice(loader, max_batches):
            inputs = batch[:, :-1].to(device)
            targets = batch[:, 1:].to(device)
            token_count = (batch[:, 1:] != PAD).sum().item()
            logits = model(inputs)
            loss = criterion(logits.flatten(0, 1), targets.reshape(-1))
            if training:
                optimizer.zero_grad(set_to_none=True)
                (loss / token_count).backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
                optimizer.step()
            loss_sum += loss.item()
            token_sum += token_count
    return loss_sum / token_sum


def save_checkpoint(
    path: Path,
    model: CharacterTransformer,
    tokenizer: CharacterTokenizer,
    epoch: int,
    val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary_path = Path(file.name)
    try:
        torch.save(
            {
                "config": asdict(model.config),
                "alphabet": tokenizer.alphabet,
                "model": model.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
            },
            temporary_path,
        )
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение посимвольной модели на сообщениях.")
    parser.add_argument("--data", type=Path, default=Path("data/dataset.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-batches", type=int, help="Лимит батчей на каждую выборку за эпоху.")
    args = parser.parse_args()

    if min(args.epochs, args.batch_size, args.context, args.width, args.heads, args.layers) < 1:
        parser.error("Число эпох, размер батча, контекст, ширина, головы и слои должны быть положительными.")
    if args.width % args.heads:
        parser.error("--width должна делиться на --heads.")
    if not math.isfinite(args.lr) or args.lr <= 0 or not 0 < args.val_fraction < 1:
        parser.error("--lr должен быть положительным, --val-fraction должна быть между 0 и 1.")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches должен быть положительным.")
    if args.checkpoint.resolve() == args.data.resolve():
        parser.error("--checkpoint и --data должны указывать на разные файлы.")
    try:
        device = resolve_device(args.device)
        messages = load_messages(args.data)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    torch.manual_seed(args.seed)
    random.Random(args.seed).shuffle(messages)
    val_count = max(1, min(len(messages) - 1, int(len(messages) * args.val_fraction)))
    val_messages, train_messages = messages[:val_count], messages[val_count:]
    alphabet = "".join(sorted({char for message in train_messages for char in message}))
    tokenizer = CharacterTokenizer(alphabet)
    train_loader = DataLoader(
        MessageWindows(train_messages, tokenizer, args.context),
        batch_size=args.batch_size, shuffle=True, collate_fn=collate_windows,
    )
    val_loader = DataLoader(
        MessageWindows(val_messages, tokenizer, args.context),
        batch_size=args.batch_size, collate_fn=collate_windows,
    )
    config = ModelConfig(tokenizer.vocab_size, args.context, args.width, args.heads, args.layers)
    model = CharacterTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(
        f"{device} | train {len(train_messages):,} | val {len(val_messages):,} | "
        f"алфавит {len(alphabet):,} | параметров {sum(p.numel() for p in model.parameters()):,}",
        flush=True,
    )
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, device, args.max_batches, optimizer)
        val_loss = run_epoch(model, val_loader, device, args.max_batches)
        print(
            f"Эпоха {epoch}/{args.epochs} | train loss {train_loss:.4f} | val loss {val_loss:.4f}",
            flush=True,
        )
        if not math.isfinite(val_loss):
            raise RuntimeError("Ошибка на проверочной выборке перестала быть конечной.")
        if val_loss < best_loss:
            save_checkpoint(args.checkpoint, model, tokenizer, epoch, val_loss)
            best_loss = val_loss
            print(f"Сохранено {args.checkpoint}", flush=True)


if __name__ == "__main__":
    main()
