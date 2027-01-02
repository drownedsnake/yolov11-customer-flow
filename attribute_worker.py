"""Fit the binary head over a frozen OMZ feature extractor, offline."""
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
    from balanced_attributes import approval, balanced_batches, evaluate

    def report(msg):
        with (run / "progress.txt").open("a", encoding="utf8") as f:
            print(msg, file=f)

    torch.set_num_threads(2)
    report("训练设备 · " + (torch.cuda.get_device_name(0) if device == "cuda" else "CPU"))
    rng = np.random.default_rng(27)
    with np.load(run / "split.npz") as data:
        y, train, val = data["y"], data["train"], data["val"]
        quality = data["quality"][val]
        deployed = data.get("deployed", np.array([]))
    with np.load(run / "initial.npz") as initial:
        w0, b0 = (torch.tensor(initial[k], device=device) for k in ("male_weight", "male_bias"))
    shape = (256, 10, 5) if w0.shape[1] == 256 else (w0.shape[1], 1, 1)
    features = np.memmap(run / "features.f32", mode="r", dtype=np.float32, shape=(len(y), *shape))
    w = torch.nn.Parameter(w0.clone())
    bias = torch.nn.Parameter(b0.clone())
    optimizer = torch.optim.Adam([w, bias], lr=opts.get("lr", .0008))
    n = int(max(np.bincount(y[train].astype(int), minlength=2)))
    report(f"每轮训练等量抽样 · 男 {n} 次、女 {n} 次。验证图保持原样。")

    def predict(ids):
        x = torch.tensor(features[ids], device=device)
        scores = torch.nn.functional.conv2d(x, w, bias).amax(dim=(2, 3)).flatten()
        return scores, torch.tensor(y[ids], device=device)

    @torch.no_grad()
    def check():
        logits = torch.cat([predict(val[i:i+64])[0] for i in range(0, len(val), 64)])
        target = torch.tensor(y[val], device=device)
        losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
        mean = (losses[target == 0].mean() + losses[target == 1].mean()) / 2
        stats = evaluate(y[val], logits.sigmoid().cpu().numpy(), quality=quality)
        return float(mean.item()), float(((logits > 0) == target.bool()).float().mean().item()), float(logits[0]), stats

    baseline = best = check()
    if deployed.size:
        if deployed.shape != y.shape:
            raise ValueError("内置模型对照样本数不一致。")
        baseline = (*baseline[:3], evaluate(y[val], deployed[val]))
    best_epoch = 0
    accepted = False
    for epoch in range(opts["epochs"] + 1):
        if epoch:
            for ids in balanced_batches(y, train, rng):
                logits, target = predict(ids)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
                loss = loss + 0.05 * ((w-w0).square().sum() + (bias-b0).square().sum())
                if not torch.isfinite(loss):
                    raise ValueError("属性训练出现无效损失。")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        metrics = check()
        ok, _ = approval(baseline[3], metrics[3], metrics[0] < baseline[0]-1e-6, opts["grouped"])
        if epoch == 0 or (ok and not accepted) or (ok == accepted and metrics[0] < best[0]-1e-6):
            best_epoch, best, accepted = epoch, metrics, ok
            np.savez(run / "best.npz", male_weight=w.detach().cpu().numpy(), male_bias=bias.detach().cpu().numpy())
        if epoch == 1 or epoch % 5 == 0:
            report(f"属性训练 · {epoch} / {opts['epochs']} 轮 · 两类平均验证损失 {metrics[0]:.4f}")
    report(f"保留第 {best_epoch} 轮 · 验证损失 {baseline[0]:.4f} → {best[0]:.4f}")
    improved, reason = approval(baseline[3], best[3], best_epoch > 0, opts["grouped"])
    for key, name in (("male", "男"), ("female", "女")):
        row = best[3][key]
        report(f"{name} · 验证 {row['total']}，判对 {row['correct']}，误判 {row['wrong']}，未判定 {row['unknown']}")
    stats = dict(initial_loss=baseline[0], loss=best[0], accuracy=best[1], first_score=best[2],
                 best_epoch=best_epoch, improved=improved, reason=reason, threshold=.7,
                 before=baseline[3], after=best[3], samples_per_class=n)
    (run / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
