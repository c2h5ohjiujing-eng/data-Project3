"""训练只读取训练/验证集，最佳权重由验证准确率决定。"""
import csv
import json
import platform
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from data import batch_iterator, prepare_batch
from models import build_model, parameter_count


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def confusion_metrics(labels, predictions, classes=10):
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    cm = np.bincount(classes * labels + predictions, minlength=classes ** 2).reshape(classes, classes)
    support = cm.sum(1)
    recall = np.divide(cm.diagonal(), support, out=np.zeros(classes, dtype=float), where=support != 0)
    precision = np.divide(cm.diagonal(), cm.sum(0), out=np.zeros(classes, dtype=float), where=cm.sum(0) != 0)
    f1 = np.divide(2 * recall * precision, recall + precision,
                   out=np.zeros(classes, dtype=float), where=(recall + precision) != 0)
    return {"accuracy": float(cm.trace() / max(1, cm.sum())), "per_class_accuracy": recall.tolist(),
            "per_class_precision": precision.tolist(), "macro_f1": float(f1.mean()),
            "support": support.tolist(), "confusion_matrix": cm.tolist()}


@torch.no_grad()
def evaluate(model, dataset, device, batch_size=256, return_predictions=False):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    probs = []
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for x, y in batch_iterator(dataset, batch_size):
        x, y = prepare_batch(x, device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item()
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
        if return_predictions:
            probs.append(logits.softmax(1).cpu().numpy())
    result = {"loss": total_loss / total, "accuracy": correct / total}
    if return_predictions:
        result["probabilities"] = np.concatenate(probs)
    return result


def train_one(name, train, val, args, device):
    seed_everything(args.seed)
    out = Path(args.output) / name
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(args.seed)
    history, best_acc, best_epoch, stale = [], -1.0, 0, 0
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tick = time.perf_counter()
        train_loss, correct, total = 0.0, 0, 0
        lr = optimizer.param_groups[0]["lr"]
        for x, y in batch_iterator(train, args.batch_size, True, generator):
            x = prepare_batch(x, device, augment=name == "improved")
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
        vr = evaluate(model, val, device, args.batch_size)
        record = {"epoch": epoch, "lr": lr, "train_loss": train_loss / total,
                  "train_accuracy": correct / total, "val_loss": vr["loss"],
                  "val_accuracy": vr["accuracy"], "seconds": time.perf_counter() - tick}
        history.append(record)
        with (out / "history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(record))
            writer.writeheader()
            writer.writerows(history)
        if vr["accuracy"] > best_acc:
            best_acc, best_epoch, stale = vr["accuracy"], epoch, 0
            torch.save({"model": name, "state_dict": model.state_dict(), "seed": args.seed,
                        "epoch": epoch, "val_accuracy": best_acc, "config": vars(args)}, out / "best.pt")
        else:
            stale += 1
        scheduler.step()
        print("{} epoch {}/{} loss {:.4f} acc {:.2%} val {:.2%} {:.1f}s".format(
            name, epoch, args.epochs, record["train_loss"], record["train_accuracy"],
            vr["accuracy"], record["seconds"]), flush=True)
        if args.patience > 0 and stale >= args.patience:
            break
    summary = {"model": name, "parameters": parameter_count(model), "best_epoch": best_epoch,
               "best_val_accuracy": best_acc, "epochs_run": len(history),
               "training_seconds": time.perf_counter() - start, "config": vars(args),
               "environment": {"python": platform.python_version(), "platform": platform.platform(),
                               "torch": torch.__version__, "device": str(device),
                               "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                               "threads": torch.get_num_threads()}}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def evaluate_checkpoint(name, test, args, device):
    out = Path(args.output) / name
    checkpoint = torch.load(out / "best.pt", map_location=device)
    model = build_model(name).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    result = evaluate(model, test, device, args.batch_size, True)
    probs = result.pop("probabilities")
    predictions = probs.argmax(1)
    labels = test[1].numpy()
    result.update(confusion_metrics(labels, predictions))
    result.update({"model": name, "checkpoint_epoch": checkpoint["epoch"], "test_size": len(labels)})
    np.savez_compressed(out / "predictions.npz", labels=labels, predictions=predictions,
                        probabilities=probs)
    (out / "test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(name, "test accuracy", result["accuracy"], flush=True)
    return result
