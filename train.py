import argparse
import json
import math
import random
from dataclasses import asdict, replace
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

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
            if logits.dtype == torch.bfloat16:
                logits = logits.float()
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


def perplexity(loss: float) -> float:
    try:
        return math.exp(loss)
    except OverflowError:
        return math.inf


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение посимвольной модели на сообщениях.")
    parser.add_argument("--data", type=Path, default=Path("data/dataset.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument(
        "--metrics", type=Path, help="Путь к журналу .txt (по умолчанию рядом с чекпоинтом)."
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=ModelConfig.layers, help="Стартовое число блоков.")
    parser.add_argument("--min-layers", type=int, help="Минимум блоков (по умолчанию стартовое число минус два, от 1).")
    parser.add_argument("--max-layers", type=int, help="Максимум блоков (по умолчанию стартовое число плюс два).")
    parser.add_argument("--fixed-architecture", action="store_true", help="Отключить изменение числа блоков.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=2, help="Число эпох без заметного снижения val loss.")
    parser.add_argument("--min-delta", type=float, default=1e-3, help="Что считать заметным снижением val loss.")
    parser.add_argument("--trial-epochs", type=int, default=2, help="Бюджет эпох на пробу другой глубины.")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-batches", type=int, help="Лимит батчей на каждую выборку за эпоху.")
    args = parser.parse_args()

    if min(args.epochs, args.batch_size, args.context, args.heads) < 1:
        parser.error("Число эпох, размер батча, контекст и число голов должны быть положительными.")
    min_layers = max(1, args.layers - 2) if args.min_layers is None else args.min_layers
    max_layers = args.layers + 2 if args.max_layers is None else args.max_layers
    if not 1 <= min_layers <= args.layers <= max_layers:
        parser.error("Нужно 1 <= --min-layers <= --layers <= --max-layers.")
    if args.patience < 1 or args.trial_epochs < 1:
        parser.error("--patience и --trial-epochs должны быть положительными.")
    if not math.isfinite(args.min_delta) or args.min_delta < 0:
        parser.error("--min-delta должен быть конечным и неотрицательным.")
    if not math.isfinite(args.lr) or args.lr <= 0 or not 0 < args.val_fraction < 1:
        parser.error("--lr должен быть положительным, --val-fraction должна быть между 0 и 1.")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches должен быть положительным.")
    checkpoint_path = args.checkpoint.resolve()
    data_path = args.data.resolve()
    if checkpoint_path == data_path:
        parser.error("--checkpoint и --data должны указывать на разные файлы.")
    metrics_path = args.metrics or args.checkpoint.parent / f"{args.checkpoint.stem}.metrics.txt"
    try:
        resolved_metrics_path = metrics_path.resolve()
        if any(
            resolved_metrics_path == path
            or (resolved_metrics_path.exists() and path.exists() and resolved_metrics_path.samefile(path))
            for path in (data_path, checkpoint_path)
        ):
            parser.error("--metrics должен указывать на отдельный файл.")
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
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size, context=args.context, heads=args.heads, layers=args.layers,
    )
    if config.width < 1:
        parser.error("MODEL_EMBEDDING_WIDTH в const.py должна быть положительной.")
    if config.width % config.heads:
        parser.error("MODEL_EMBEDDING_WIDTH в const.py должна делиться на --heads.")
    try:
        model = CharacterTransformer(config).to(device)
    except ValueError as error:
        parser.error(str(error))
    train_loader = DataLoader(
        MessageWindows(train_messages, tokenizer, args.context),
        batch_size=args.batch_size, shuffle=True, collate_fn=collate_windows,
    )
    val_loader = DataLoader(
        MessageWindows(val_messages, tokenizer, args.context),
        batch_size=args.batch_size, collate_fn=collate_windows,
    )
    learning_rate = args.lr
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    adaptive_depth = not args.fixed_architecture and min_layers < max_layers
    try:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_file = metrics_path.open("w", encoding="utf-8")
    except OSError as error:
        parser.error(str(error))

    print(
        f"{device} | train {len(train_messages):,} | val {len(val_messages):,} | "
        f"алфавит {len(alphabet):,} | параметров {sum(p.numel() for p in model.parameters()):,}",
        flush=True,
    )
    with metrics_file:
        print(
            "epoch\ttrain_loss\tval_loss\ttrain_perplexity\tval_perplexity\tepoch_seconds"
            "\tlayers\tparameters\tlr\tphase",
            file=metrics_file, flush=True,
        )
        print(f"Метрики записываются в {metrics_path}", flush=True)
        best_loss = float("inf")
        best_config = config
        best_weights: dict[str, torch.Tensor] = {}
        plateau_loss = float("inf")
        stale_epochs = 0
        trial_end = 0
        tried_depths: set[tuple[int, int]] = set()
        for epoch in range(1, args.epochs + 1):
            in_trial = epoch <= trial_end
            started_at = perf_counter()
            train_loss = run_epoch(model, train_loader, device, args.max_batches, optimizer)
            val_loss = run_epoch(model, val_loader, device, args.max_batches)
            epoch_seconds = perf_counter() - started_at
            parameter_count = sum(parameter.numel() for parameter in model.parameters())
            layers = model.config.layers
            phase = "trial" if in_trial else "train"
            print(
                f"{epoch}\t{train_loss:.8g}\t{val_loss:.8g}\t"
                f"{perplexity(train_loss):.8g}\t{perplexity(val_loss):.8g}\t{epoch_seconds:.3f}"
                f"\t{layers}\t{parameter_count}\t{learning_rate:.8g}\t{phase}",
                file=metrics_file, flush=True,
            )
            print(
                f"Эпоха {epoch}/{args.epochs} | блоков {layers} | параметров {parameter_count:,} | "
                f"lr {learning_rate:.3g} | train loss {train_loss:.4f} | val loss {val_loss:.4f}",
                flush=True,
            )
            if not math.isfinite(val_loss):
                raise RuntimeError("Ошибка на проверочной выборке перестала быть конечной.")
            if val_loss < best_loss:
                save_checkpoint(args.checkpoint, model, tokenizer, epoch, val_loss)
                best_loss = val_loss
                best_config = model.config
                if adaptive_depth:
                    best_weights = {name: tensor.to("cpu", copy=True) for name, tensor in model.state_dict().items()}
                print(f"Сохранено {args.checkpoint}", flush=True)

            if in_trial:
                if epoch == trial_end:
                    if model.config == best_config:
                        print(f"Проба принята, блоков {layers}", flush=True)
                    else:
                        print(f"Проба отклонена, возвращаемся к {best_config.layers} блокам", flush=True)
                        if epoch < args.epochs:
                            del model, optimizer
                            model = CharacterTransformer(best_config)
                            model.load_state_dict(best_weights)
                            model.to(device)
                            optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
                    plateau_loss = best_loss
                    stale_epochs = 0
                continue

            if val_loss < plateau_loss - args.min_delta:
                plateau_loss = val_loss
                stale_epochs = 0
                continue
            stale_epochs += 1
            if stale_epochs < args.patience or epoch == args.epochs:
                continue

            stale_epochs = 0
            learning_rate = max(args.lr * 0.01, learning_rate * 0.5)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            print(f"Плато на валидации, скорость обучения {learning_rate:.3g}", flush=True)

            if not adaptive_depth or args.epochs - epoch < args.trial_epochs:
                continue
            base_layers = best_config.layers
            for candidate_layers in (base_layers - 1, base_layers + 1):
                if not min_layers <= candidate_layers <= max_layers:
                    continue
                if (base_layers, candidate_layers) in tried_depths:
                    continue
                tried_depths.add((base_layers, candidate_layers))
                del model, optimizer
                model = CharacterTransformer(replace(best_config, layers=candidate_layers))
                model.inherit_weights(best_weights, base_layers)
                model.to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
                trial_end = epoch + args.trial_epochs
                print(f"Пробуем {candidate_layers} блоков до эпохи {trial_end}", flush=True)
                break

        print(f"Лучший результат | val loss {best_loss:.4f} | блоков {best_config.layers}", flush=True)


if __name__ == "__main__":
    main()
