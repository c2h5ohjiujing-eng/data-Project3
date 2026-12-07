"""从真实日志和冻结的测试预测绘图；图中索引对应官方测试集。"""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from data import CLASSES, prepare_batch, load_cifar
from models import build_model

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 180})


def read_history(path):
    with Path(path).open(encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def grad_cam(model, image, target_class, device):
    activation = []
    def hook(module, inputs, output):
        output.retain_grad()
        activation.append(output)
    handle = model.features[-3].register_forward_hook(hook)
    try:
        model.zero_grad(set_to_none=True)
        output = model(prepare_batch(image.unsqueeze(0), device))
        output[0, int(target_class)].backward()
        a = activation[0]
        weights = a.grad.mean((2, 3), keepdim=True)
        cam = (weights * a).sum(1, keepdim=True).relu()
        cam = torch.nn.functional.interpolate(cam, (32, 32), mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        return (cam - cam.min()) / max(1e-8, float(cam.max() - cam.min()))
    finally:
        handle.remove()


def build_plots(data_root="data", results_root="results"):
    root = Path(results_root)
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    histories = {name: read_history(root / name / "history.csv") for name in ["baseline", "improved"]}
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.7), constrained_layout=True)
    for column, (name, hist) in enumerate(histories.items()):
        e = [r["epoch"] for r in hist]
        for key, label, style in [("train", "Train", "-"), ("val", "Validation", "--")]:
            axes[0, column].plot(e, [r[key + "_loss"] for r in hist], style, label=label)
            axes[1, column].plot(e, [100 * r[key + "_accuracy"] for r in hist], style, label=label)
        axes[0, column].set_title(name.capitalize())
        axes[0, column].set_ylabel("Cross-entropy loss")
        axes[1, column].set_ylabel("Accuracy (%)")
        axes[1, column].set_xlabel("Epoch")
        for ax in axes[:, column]:
            ax.grid(alpha=0.2)
            ax.legend(fontsize=9)
    fig.savefig(out / "learning_curves.png")
    plt.close(fig)

    metrics = json.loads((root / "improved/test_metrics.json").read_text())
    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(7.8, 6.6), constrained_layout=True)
    im = ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > 600 else "#172b4d")
    ax.set_xticks(range(10), CLASSES, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(10), CLASSES, fontsize=9)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Row-normalized proportion")
    fig.savefig(out / "confusion_matrix.png")
    plt.close(fig)

    predictions = np.load(root / "improved/predictions.npz")
    labels, pred, probs = [predictions[k] for k in ["labels", "predictions", "probabilities"]]
    dataset = load_cifar(data_root, train=False, download=False)
    wrong = np.flatnonzero(labels != pred)
    confidence = probs.max(1)
    ordered = wrong[np.argsort(-confidence[wrong], kind="stable")]
    selected, pairs = [], set()
    for i in ordered:
        pair = (int(labels[i]), int(pred[i]))
        if pair not in pairs:
            selected.append(int(i))
            pairs.add(pair)
        if len(selected) == 8:
            break
    fig, axes = plt.subplots(2, 4, figsize=(10, 4.7), constrained_layout=True)
    for ax, i in zip(axes.flat, selected):
        ax.imshow(dataset.data[i], interpolation="nearest")
        ax.set_title("#{}  {:.1%}\nTrue: {}\nPred: {}".format(i, confidence[i], CLASSES[labels[i]], CLASSES[pred[i]]), fontsize=9)
        ax.axis("off")
    fig.savefig(out / "misclassified.png")
    plt.close(fig)
    error_records = [{"index": i, "true": CLASSES[labels[i]], "predicted": CLASSES[pred[i]],
                      "confidence": float(confidence[i])} for i in selected]
    (root / "error_examples.json").write_text(json.dumps(error_records, indent=2), encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("improved").to(device)
    model.load_state_dict(torch.load(root / "improved/best.pt", map_location=device)["state_dict"])
    model.eval()
    correct = np.flatnonzero(labels == pred)
    cam_ids = [int(correct[0]), int(correct[1]), *selected[:2]]
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 4.8), constrained_layout=True)
    for col, i in enumerate(cam_ids):
        image = dataset.data[i]
        tensor = torch.from_numpy(image.transpose(2, 0, 1).copy())
        heat = grad_cam(model, tensor, pred[i], device)
        axes[0, col].imshow(image, interpolation="nearest")
        axes[0, col].set_title("#{}: {} -> {}".format(i, CLASSES[labels[i]], CLASSES[pred[i]]), fontsize=8)
        axes[1, col].imshow(image, interpolation="nearest")
        axes[1, col].imshow(heat, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        for row in range(2):
            axes[row, col].axis("off")
    fig.savefig(out / "grad_cam.png")
    plt.close(fig)
    (root / "gradcam_examples.json").write_text(json.dumps({"indices": cam_ids, "target": "predicted class",
                "layer": "features[-3] (last SE output, 8x8)", "overlay_alpha": 0.45}, indent=2), encoding="utf-8")
    print("Figures generated:", out, flush=True)


if __name__ == "__main__":
    build_plots()
