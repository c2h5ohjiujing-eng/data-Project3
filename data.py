"""固定分层划分与批量张量预处理；验证集和测试集永不增强。"""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


class CachedCIFAR:
    def __init__(self, images, labels):
        self.data = images
        self.targets = labels.tolist()

    def __len__(self):
        return len(self.targets)


def load_cifar(root, train=True, download=True):
    cache = Path(root) / "cifar10_mirror.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as arrays:
            key = "train" if train else "test"
            x, y = arrays[key + "_images"], arrays[key + "_labels"]
        if x.shape != ((50000 if train else 10000), 32, 32, 3):
            raise ValueError("Invalid CIFAR-10 cache image shape")
        if x.dtype != np.uint8 or y.shape != (len(x),) or np.any((y < 0) | (y > 9)):
            raise ValueError("Invalid CIFAR-10 cache values")
        return CachedCIFAR(x, y)
    from torchvision.datasets import CIFAR10
    return CIFAR10(root, train=train, download=download)


def stratified_split(labels, seed=20261207, val_per_class=500):
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    train, val = [], []
    for c in range(10):
        indices = np.flatnonzero(labels == c)
        if not 0 < val_per_class < len(indices):
            raise ValueError("val_per_class must leave training samples in every class")
        rng.shuffle(indices)
        val.extend(indices[:val_per_class].tolist())
        train.extend(indices[val_per_class:].tolist())
    return np.array(sorted(train)), np.array(sorted(val))


def load_data(root, seed, output):
    train = load_cifar(root, train=True, download=True)
    test = load_cifar(root, train=False, download=True)
    ti, vi = stratified_split(train.targets, seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "split_indices.npz", train=ti, val=vi)
    fingerprint = hashlib.sha256(ti.tobytes() + vi.tobytes()).hexdigest()
    meta = {"seed": seed, "train": len(ti), "validation": len(vi), "test": len(test),
            "train_per_class": 4500, "validation_per_class": 500, "test_per_class": 1000,
            "split_sha256": fingerprint, "classes": CLASSES,
            "normalization_mean": MEAN, "normalization_std": STD}
    provenance = Path(root) / "mirror_provenance.json"
    meta["source"] = json.loads(provenance.read_text(encoding="utf-8")) if provenance.exists() else {"provider": "torchvision.datasets.CIFAR10"}
    (output / "data_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    x = torch.from_numpy(train.data.transpose(0, 3, 1, 2).copy())
    y = torch.tensor(train.targets, dtype=torch.long)
    tx = torch.from_numpy(test.data.transpose(0, 3, 1, 2).copy())
    ty = torch.tensor(test.targets, dtype=torch.long)
    return (x[ti], y[ti]), (x[vi], y[vi]), (tx, ty), meta


def prepare_batch(x, device, augment=False):
    """等效于 ToTensor/Normalize；增强为逐图独立的补零裁剪和水平翻转。"""
    x = x.to(device=device, dtype=torch.float32) / 255.0
    if augment:
        n = len(x)
        padded = F.pad(x, (4, 4, 4, 4))
        offsets = torch.randint(0, 9, (n, 2), device=device)
        rows = offsets[:, 0, None, None] + torch.arange(32, device=device)[None, :, None]
        cols = offsets[:, 1, None, None] + torch.arange(32, device=device)[None, None, :]
        flat = (rows * 40 + cols).reshape(n, 1, 1024).expand(-1, 3, -1)
        x = padded.flatten(2).gather(2, flat).reshape(n, 3, 32, 32)
        flip = torch.rand(n, 1, 1, 1, device=device) < 0.5
        x = torch.where(flip, x.flip(3), x)
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std


def batch_iterator(dataset, batch_size, shuffle=False, generator=None):
    x, y = dataset
    order = torch.randperm(len(y), generator=generator) if shuffle else torch.arange(len(y))
    for ids in order.split(batch_size):
        yield x[ids], y[ids]
