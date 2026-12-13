"""Train or evaluate the fixed Polyp-PVT baseline and PDC pair."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[3]
SPLIT = "2d65c462aa9404f54ea8612d147e8484c813fb611493364548f0c3ee000c9513"
CONFIGS = {
    "baseline": "6f8673d3e7462eff44d41c01a954bc9a64b964b272c4ad709ca122079bf59fa1",
    "pdc": "1b1e9a9fab33247f8aa67439586cfa8c2d124da2f6486866ebc08015b967d9eb",
}


def read(path):
    return path.read_text(encoding="utf-8")


def load_config(path):
    cfg = json.loads(read(path))
    encoded = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != CONFIGS.get(cfg["mode"]):
        raise ValueError("Expected an unchanged Polyp-PVT seed42 baseline or PDC configuration")
    return cfg


def source_digest():
    base = ROOT / "src" / "dirags"
    files = ["cross_backbone/" + name + ".py" for name in
             ("backbone_3", "backbone_3_cli", "backbone_1", "backbone_1_data")]
    files += ["datasets/kvasir_seg.py", "datasets/splits.py", "methods/pdc.py",
              "methods/pdc_common.py", "methods/pdc_integration.py", "training/common.py",
              "training/dual_view.py", "integrations/backbone_3.py", "integrations/source.py"]
    return hashlib.sha256("".join(read(base / name) for name in files).encode()).hexdigest()


def state_digest(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@contextmanager
def lock(path, *, wait=False):
    # OS locks are released on process exit, including after a crash.
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def check_pair(parent, identity):
    from ..training.common import atomic_write_json
    path = parent / "backbone_3_seed42_pair.json"
    pair = {k: v for k, v in identity.items() if k != "config"}
    with lock(path.with_suffix(".lock"), wait=True):
        if path.exists():
            if json.loads(read(path)) != pair:
                raise ValueError("Paired runs must match initialization, sources, environment and split")
        else:
            atomic_write_json(pair, path)


def learning_rate(cfg, epoch):
    sched = cfg["scheduler"]
    return cfg["optimizer"]["learning_rate"] * sched["decay_rate"] ** (epoch // sched["decay_epoch"])


def validate_history(cfg, history, epoch):
    if not 1 <= epoch <= cfg["epochs"] or len(history) != epoch:
        raise ValueError("Incomplete training history")
    for i, row in enumerate(history, 1):
        if (row["epoch"] != i or row["optimizer_steps"] != 600
                or row["learning_rate"] != learning_rate(cfg, i)
                or not 0 <= row["val_iou"] <= 1 or not 0 <= row["val_dice"] <= 1
                or not all(math.isfinite(x) for x in row.values())):
            raise ValueError(f"Invalid training record at epoch {i}")
    return max(history, key=lambda r: r["val_iou"])


def train(args, cfg):
    import torch
    import timm
    import torchvision
    from ..integrations.backbone_3 import build_model, check_loss
    from ..integrations.registry import profile
    from ..training.common import set_determinism, atomic_write_json
    from ..evaluation.ood import checkpoint_sha256
    from .backbone_1_data import build_source_loaders

    out = args.output_dir.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with lock(out.parent / f".backbone_3_{cfg['mode']}_seed42.lock"):
        if args.resume:
            if not (out / "latest.pt").is_file():
                raise FileNotFoundError("Resume requires the original run directory and latest.pt")
            if (out / "metrics.json").exists() and json.loads(read(out / "metrics.json"))["status"] == "complete":
                raise ValueError("Run is already complete")
        elif out.exists():
            raise FileExistsError("Use a fresh run directory or --resume")

        import numpy as np
        import PIL
        set_determinism(args.seed)
        train_loader, val_loader, manifest = build_source_loaders(
            args.split, args.data_root, pdc=cfg["mode"] == "pdc", num_workers=cfg["num_workers"])
        if manifest["sha256"] != SPLIT:
            raise ValueError("Expected the fixed Kvasir-SEG membership and order")
        digest = checkpoint_sha256(args.pretrained)
        check_loss()
        model = build_model(args.pretrained)
        if checkpoint_sha256(args.pretrained) != digest:
            raise ValueError("Initialization file changed during model construction")
        identity = dict(config=cfg, split=SPLIT, upstream=profile("backbone_3"),
                        sources=source_digest(), pretrained_sha256=digest, initial_sha256=state_digest(model),
                        numpy=np.__version__, pillow=PIL.__version__,
                        torch=str(torch.__version__), torchvision=str(torchvision.__version__), timm=timm.__version__)
        if args.resume and json.loads(read(out / "identity.json")) != identity:
            raise ValueError("Resume configuration, source or initialization mismatch")
        check_pair(out.parent, identity)
        if not args.resume:
            out.mkdir()
            atomic_write_json(identity, out / "identity.json")
        model.to("cuda:0")
        opt = cfg["optimizer"]
        optimizer = torch.optim.AdamW(model.parameters(), lr=opt["learning_rate"], weight_decay=opt["weight_decay"],
                                      betas=tuple(opt["betas"]), eps=opt["epsilon"])
        fit(model, optimizer, train_loader, val_loader, out, identity, args.resume, "cuda:0")


def fit(model, optimizer, train_loader, val_loader, out, identity, resume, device):
    from .backbone_3 import train_epoch, validate
    from ..training.common import (atomic_torch_save, atomic_write_json, load_training_checkpoint,
                                    _capture_rng_state, _restore_rng_state)
    from ..evaluation.ood import checkpoint_sha256

    cfg = identity["config"]
    latest = out / "latest.pt"
    selected = out / "best_source_val_iou.pt"
    history, best = [], None
    if resume:
        saved = load_training_checkpoint(latest, "cpu")
        history, best = saved["history"], saved["best"]
        row = validate_history(cfg, history, saved["epoch"])
        if (saved["identity"] != identity or best["identity"] != identity or best["record"] != row
                or saved["scheduler"] != dict(epoch=len(history), rule=cfg["scheduler"])):
            raise ValueError("Inconsistent rolling checkpoint")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        atomic_torch_save(best, selected)
        _restore_rng_state(saved["rng"], train_loader)
        del saved

    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        lr = learning_rate(cfg, epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss, steps = train_epoch(model, optimizer, train_loader, cfg, device, epoch)
        row = dict(epoch=epoch, learning_rate=lr, optimizer_steps=steps, train_loss=loss,
                   **validate(model, val_loader, device))
        history.append(row)
        if validate_history(cfg, history, epoch)["epoch"] == epoch:
            best = dict(identity=identity, record=row,
                        model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            atomic_torch_save(best, selected)
        atomic_torch_save(dict(identity=identity, epoch=epoch, history=history, best=best,
                               model=model.state_dict(), optimizer=optimizer.state_dict(),
                               scheduler=dict(epoch=epoch, rule=cfg["scheduler"]),
                               rng=_capture_rng_state(train_loader)), latest)
        atomic_write_json(history, out / "history.json")
        print(f"epoch={epoch} val_iou={row['val_iou']:.6f} best_epoch={best['record']['epoch']}", flush=True)
    atomic_write_json(history, out / "history.json")
    atomic_write_json(dict(status="complete", completed_epochs=len(history), best=best["record"],
                           checkpoint_sha256=checkpoint_sha256(selected)), out / "metrics.json")


def load_selected(path, cfg):
    import torch
    from ..evaluation.ood import checkpoint_sha256
    from ..training.common import load_training_checkpoint
    from ..integrations.registry import profile

    run = path.parent
    identity = json.loads(read(run / "identity.json"))
    metrics = json.loads(read(run / "metrics.json"))
    best = validate_history(cfg, json.loads(read(run / "history.json")), cfg["epochs"])
    if (identity["config"] != cfg or identity["split"] != SPLIT or identity["upstream"] != profile("backbone_3")
            or identity["sources"] != source_digest() or metrics["status"] != "complete"
            or metrics["completed_epochs"] != cfg["epochs"] or metrics["best"] != best
            or metrics["checkpoint_sha256"] != checkpoint_sha256(path)):
        raise ValueError("Expected completed source-only training and its selected checkpoint")
    saved = load_training_checkpoint(path, "cpu")
    if (saved["identity"] != identity or saved["record"] != best
            or not all(torch.isfinite(t).all() for t in saved["model"].values())):
        raise ValueError("Invalid selected checkpoint")
    return saved, metrics["checkpoint_sha256"]


def evaluate(args, cfg):
    import torch
    from ..integrations.backbone_3 import build_model
    from ..training.common import atomic_write_json
    from ..evaluation.ood import evaluate_pairs, summarize_rows, summarize_domains
    from ..evaluation.ood_manifest import (DATASETS, MANIFEST_SHA256, load_manifest,
                                           verify_target_pairs, validate_rows)
    from .backbone_3 import PredictionBridge

    saved, digest = load_selected(args.checkpoint, cfg)
    model = build_model()
    model.load_state_dict(saved["model"], strict=True)
    epoch = saved["record"]["epoch"]
    del saved
    if args.check_only:
        print(f"PASS Polyp-PVT {cfg['mode']} selected epoch {epoch}")
        return

    out = args.output_dir
    if out.exists():
        raise FileExistsError("Use a fresh evaluation directory")
    records = load_manifest(args.manifest)
    pairs = verify_target_pairs(records, {d: getattr(args, d.lower()) for d in DATASETS})
    model = PredictionBridge(model).to("cuda:0").eval()
    rows, domains = [], {}
    with torch.inference_mode():
        for domain in DATASETS:
            current = evaluate_pairs(model, pairs[domain], torch.device("cuda:0"))
            validate_rows(current, [r for r in records if r["dataset"] == domain])
            domains[domain] = summarize_rows(current)
            rows.extend(current)
    result = dict(status="complete", mode=cfg["mode"], best_epoch=epoch, checkpoint_sha256=digest,
                  manifest_sha256=MANIFEST_SHA256, domains=domains, aggregate=summarize_domains(domains))
    out.mkdir(parents=True)
    with (out / "per_image.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_write_json(result, out / "metrics.json")
    print(result["aggregate"]["target_mean"])


def main(evaluation=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=[42], default=42)
    parser.add_argument("--gpu", type=int, help="Physical GPU index")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check-config", action="store_true")
    if evaluation:
        parser.add_argument("--checkpoint", type=Path)
        parser.add_argument("--check-only", action="store_true", help="Strict CPU restore only")
        parser.add_argument("--manifest", type=Path, default=ROOT / "splits/ood4_seed42.json")
        for name in ("clinicdb", "colondb", "etis", "polypgen"):
            parser.add_argument("--" + name, type=Path)
    else:
        parser.add_argument("--split", type=Path, default=ROOT / "splits/kvasir_seed42.json")
        parser.add_argument("--data-root", type=Path)
        parser.add_argument("--pretrained", type=Path)
        parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.check_config:
        print(f"PASS Polyp-PVT {cfg['mode']} seed42")
        return
    cpu_check = evaluation and args.check_only
    fields = ["checkpoint"] if evaluation else ["pretrained", "data_root"]
    if not cpu_check:
        fields.extend(["gpu", "output_dir"])
        if evaluation:
            fields.extend(["clinicdb", "colondb", "etis", "polypgen"])
    for field in fields:
        if getattr(args, field) is None:
            parser.error("missing --" + field.replace("_", "-"))
    if args.gpu is not None and args.gpu < 0:
        parser.error("Expected a nonnegative physical GPU index")
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if cpu_check else str(args.gpu)
    import torch
    if not cpu_check and torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA device")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    (evaluate if evaluation else train)(args, cfg)
