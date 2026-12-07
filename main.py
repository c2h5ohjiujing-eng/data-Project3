"""python main.py train / evaluate / plots / predict"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
from pathlib import Path
import torch
from data import load_data, prepare_batch, CLASSES
from engine import train_one, evaluate_checkpoint
from models import build_model


def parser():
    p = argparse.ArgumentParser(description="CIFAR-10 CNN 实验三")
    p.add_argument("command", choices=["train", "evaluate", "plots", "predict"])
    p.add_argument("--model", choices=["baseline", "improved", "all"], default="all")
    p.add_argument("--data", default="data")
    p.add_argument("--output", default="results")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--patience", type=int, default=0, help="0 表示关闭早停")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--image", help="predict 命令的输入图片")
    return p


def main():
    args = parser().parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.threads < 1:
        raise ValueError("epochs/batch-size/lr/threads 必须为正数")
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    names = ["baseline", "improved"] if args.model == "all" else [args.model]
    if args.command == "plots":
        from visualize import build_plots
        build_plots(args.data, args.output)
        return
    if args.command == "predict":
        import numpy as np
        from PIL import Image
        name = "improved" if args.model == "all" else args.model
        if not args.image:
            raise ValueError("请提供 --image 文件路径")
        model = build_model(name).to(device)
        model.load_state_dict(torch.load(Path(args.output) / name / "best.pt", map_location=device)["state_dict"])
        model.eval()
        image = np.array(Image.open(args.image).convert("RGB").resize((32, 32)))
        x = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0)
        with torch.no_grad():
            probs = model(prepare_batch(x, device)).softmax(1)[0].cpu()
        for i in probs.argsort(descending=True)[:3]:
            print("{}: {:.2%}".format(CLASSES[i], probs[i].item()))
        return
    train, val, test, _ = load_data(args.data, args.seed, args.output)
    if args.command == "train":
        for name in names:
            train_one(name, train, val, args, device)
        # 此命令不在测试集上评估；冻结训练方案后另行 evaluate。
    else:
        for name in names:
            evaluate_checkpoint(name, test, args, device)


if __name__ == "__main__":
    main()
