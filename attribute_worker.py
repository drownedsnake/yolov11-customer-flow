"""Fine-tune the 1x1 classification kernel over frozen OMZ features in a separate process."""
import json
from pathlib import Path
import sys


def fit(run):
    opts = json.loads((run / "options.json").read_text())
    gpu_dir = Path(__file__).resolve().parent / "gpu"
    device = opts["device"]
    if device == "cuda" and (gpu_dir / "torch").is_dir():
        sys.path.insert(0, str(gpu_dir))
    import numpy as np
    import torch

    def report(msg):
        with (run / "progress.txt").open("a", encoding="utf8") as f:
            print(msg, file=f)

    torch.set_num_threads(2)
    report("训练设备 · " + (torch.cuda.get_device_name(0) if device == "cuda" else "CPU"))
    rng = np.random.default_rng(27)
    with np.load(run / "split.npz") as data:
        y, train, val = data["y"], data["train"], data["val"]
    features = np.memmap(run / "features.f32", mode="r", dtype=np.float32, shape=(len(y), 256, 10, 5))
    with np.load(run / "initial.npz") as initial:
        w0, b0 = (torch.tensor(initial[k], device=device) for k in ("male_weight", "male_bias"))
    w = torch.nn.Parameter(w0.clone())
    bias = torch.nn.Parameter(b0.clone())
    optimizer = torch.optim.Adam([w, bias], lr=.0008)
    counts = np.bincount(y[train].astype(int), minlength=2)
    weights = torch.tensor(len(train)/(2*counts), dtype=torch.float32, device=device)

    def predict(ids):
        x = torch.tensor(features[ids], device=device)
        scores = torch.nn.functional.conv2d(x, w, bias).amax(dim=(2, 3)).flatten()
        return scores, torch.tensor(y[ids], device=device)

    @torch.no_grad()
    def check():
        total, correct, first = 0., 0, None
        for i in range(0, len(val), 64):
            logits, target = predict(val[i:i+64])
            if i == 0:
                first = float(logits[0].item())
            total += torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="sum").item()
            correct += int(((logits > 0) == target.bool()).sum().item())
        return total / len(val), correct / len(val), first

    baseline = best = check()
    best_epoch = 0
    for epoch in range(opts["epochs"] + 1):
        if epoch:
            order = rng.permutation(train)
            for i in range(0, len(order), 48):
                logits, target = predict(order[i:i+48])
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, weight=weights[target.long()])
                loss = loss + 0.05 * ((w-w0).square().sum() + (bias-b0).square().sum())
                if not torch.isfinite(loss):
                    raise ValueError("属性训练出现无效损失。")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        metrics = check()
        if epoch == 0 or metrics[0] < best[0] - 1e-6:
            best_epoch, best = epoch, metrics
            np.savez(run / "best.npz", male_weight=w.detach().cpu().numpy(), male_bias=bias.detach().cpu().numpy())
        if epoch == 1 or epoch % 5 == 0:
            report(f"属性训练 · {epoch} / {opts['epochs']} 轮 · 验证损失 {metrics[0]:.4f}")
    report(f"保留第 {best_epoch} 轮 · 验证损失 {baseline[0]:.4f} → {best[0]:.4f}")
    stats = dict(initial_loss=baseline[0], loss=best[0], accuracy=best[1], first_score=best[2],
                 best_epoch=best_epoch, improved=best_epoch > 0)
    (run / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
