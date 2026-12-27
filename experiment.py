"""Seeded training runs shared by the notebooks in ablations/.

    python experiment.py --name linear_full --interaction linear --seeds 0 1 2

Writes results/<name>/seed<k>/ with the checkpoint, predictions and metrics.json.
Finished seeds are skipped. Batch size and mask cache can be set with the
QDR_BATCH_SIZE and QDR_MASK_CACHE environment variables (see config.py).
"""
import argparse, json, os, random, time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from torch.optim import AdamW
from torch.utils.data import DataLoader

import config as C
import train as T
from data.dataset import get_loaders
from model.classifier import DRNet
from model.multistage import MultiStageQDRNet
from utils import compute_all


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)   # bilinear-upsample backward has no det. kernel


class EfficientNetBaseline(nn.Module):
    """Image-only EfficientNet-B0. Exposes .backbone.features for train.py's freeze helpers."""
    def __init__(self):
        super().__init__()
        m = tvm.efficientnet_b0(weights="DEFAULT")
        ch = m.classifier[-1].in_features
        self.backbone = nn.Module()
        self.backbone.features = m.features
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.LayerNorm(ch),
                                  nn.Dropout(C.DROPOUT), nn.Linear(ch, C.NUM_CLASSES))

    def forward(self, fundus, masks=None):
        return self.head(self.backbone.features(fundus))


def build_model(cfg):
    """cfg keys: backbone, interaction, bottleneck, no_masks, no_hook, no_cbam. Saved in each checkpoint."""
    backbone = cfg.get("backbone", "drnet")
    if backbone == "multistage_b0":
        return MultiStageQDRNet(interaction=cfg["interaction"], width=cfg["bottleneck"],
                                no_masks=cfg.get("no_masks", False))
    if backbone == "efficientnet_b0":
        return EfficientNetBaseline()
    return DRNet(interaction_mode=cfg["interaction"], bottleneck_dim=cfg.get("bottleneck", 4),
                 use_hook=not cfg.get("no_hook"), use_cbam=not cfg.get("no_cbam"))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps, prs = [], [], []
    for fundus, masks, lbl in loader:
        logits = model(fundus.to(device), masks.to(device))
        prs.append(F.softmax(logits, 1).cpu().numpy())
        ps += logits.argmax(1).cpu().tolist(); ys += lbl.tolist()
    return np.array(ys), np.array(ps), np.vstack(prs)


def messidor_loader():
    import messidor_inference as mi
    df = pd.read_csv(mi.MESSIDOR_CSV)
    df = df[df["adjudicated_gradable"] == 1].reset_index(drop=True)
    ds = mi.MessidorDataset(df, mi.MESSIDOR_IMG, mi.MESSIDOR_CACHE)
    return DataLoader(ds, batch_size=C.BATCH_SIZE, shuffle=False, num_workers=C.NUM_WORKERS)


def train_one(cfg, seed, loaders, out_dir, device, messidor=None):
    os.makedirs(out_dir, exist_ok=True)
    set_seed(seed)
    C.ZERO_MASKS = bool(cfg.get("no_masks"))
    train_loader, val_loader, test_loader = loaders
    model = build_model(cfg).to(device)
    print(f"[{cfg['name']} seed {seed}] params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    T.freeze_backbone(model)
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=C.LEARNING_RATE, weight_decay=C.WEIGHT_DECAY)
    scheduler = T.make_scheduler(optimizer, C.EPOCHS, C.WARMUP_EPOCHS)
    criterion = T.FocalOrdinalLoss()
    best_f1, patience, unfrozen = -1.0, 0, False
    log = {"epoch": [], "train_loss": [], "val_loss": [], "train_f1": [], "val_f1": [], "sec": []}
    ckpt_path = os.path.join(out_dir, "best_model.pt")

    for epoch in range(1, C.EPOCHS + 1):
        t0 = time.time()
        if not unfrozen and epoch > T.FREEZE_EPOCHS:
            T.unfreeze_backbone(model); unfrozen = True
            optimizer, scheduler = T.make_unfrozen_optimizer(model)
        tr_loss, tr_m = T.run_epoch(model, train_loader, optimizer, criterion, device, True)
        vl_loss, vl_m = T.run_epoch(model, val_loader, optimizer, criterion, device, False)
        scheduler.step()
        for k, v in (("epoch", epoch), ("train_loss", tr_loss), ("val_loss", vl_loss),
                     ("train_f1", tr_m["f1"]), ("val_f1", vl_m["f1"]), ("sec", time.time() - t0)):
            log[k].append(v)
        print(f"  ep {epoch:2d} loss {tr_loss:.3f}/{vl_loss:.3f} F1 {tr_m['f1']:.2f}/{vl_m['f1']:.2f} ({log['sec'][-1]:.0f}s)", flush=True)
        if vl_m["f1"] > best_f1:
            best_f1, patience = vl_m["f1"], 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "val_metrics": json.loads(json.dumps(vl_m, default=lambda v: np.asarray(v).tolist())),
                        "cfg": cfg, "seed": seed}, ckpt_path)
        else:
            patience += 1
            if patience >= C.PATIENCE:
                break
    log["best_epoch"] = log["epoch"][int(np.argmax(log["val_f1"]))]
    json.dump(log, open(os.path.join(out_dir, "log.json"), "w"), indent=1)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state"])
    for tag, loader in (("val_", val_loader), ("test_", test_loader)) + ((("messidor_", messidor),) if messidor else ()):
        y, p, pr = predict(model, loader, device)
        np.save(os.path.join(out_dir, f"{tag}labels.npy"), y)
        np.save(os.path.join(out_dir, f"{tag}preds.npy"), p)
        np.save(os.path.join(out_dir, f"{tag}probs.npy"), pr)
    m = compute_all(*[np.load(os.path.join(out_dir, f"test_{x}.npy")) for x in ("labels", "preds", "probs")])
    m["params_total"] = sum(p.numel() for p in model.parameters())
    m["best_epoch"] = log["best_epoch"]
    # The scheduler treats this file as the completion marker.
    metrics_path = os.path.join(out_dir, "metrics.json")
    with open(metrics_path + ".tmp", "w") as output:
        json.dump(m, output, indent=1, default=float)
    os.replace(metrics_path + ".tmp", metrics_path)
    print(f"[{cfg['name']} seed {seed}] TEST acc {m['acc']:.2f}  QWK {m['qwk']:.4f}  macroF1 {m['f1_macro']:.2f}", flush=True)
    return m


# Used by the localisation cells in the notebooks.
class GradCAM:
    """Grad-CAM on the feature map entering the bottleneck: the CBAM fusion output in the full model,
    and the backbone output without CBAM, so variants are compared at the same position."""
    def __init__(self, model):
        self.model, self.act, self.grad = model, None, None

        def pre(m, inp):
            a = inp[0]
            if a.requires_grad:            # skipped in no-grad passes (deletion/insertion)
                a.register_hook(lambda g: setattr(self, "grad", g))
            self.act = a
        model.bottleneck.register_forward_pre_hook(pre)

    def __call__(self, x, masks, cls=None):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x, masks)
        cls = logits.argmax(1) if cls is None else cls
        logits.gather(1, cls.view(-1, 1)).sum().backward()
        w = self.grad.mean((2, 3), keepdim=True)
        cam = F.relu((w * self.act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / (cam.flatten(1).max(1).values.view(-1, 1, 1) + 1e-8)
        return cam.detach().cpu().numpy(), logits.detach(), cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--backbone", default="drnet", choices=["drnet", "efficientnet_b0", "multistage_b0"])
    ap.add_argument("--interaction", default="hadamard",
                    choices=["hadamard", "linear", "vqc"])
    ap.add_argument("--bottleneck", type=int, default=4)
    ap.add_argument("--no-masks", action="store_true")
    ap.add_argument("--no-hook", action="store_true")
    ap.add_argument("--no-cbam", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=None, help="override config.EPOCHS (debug only)")
    ap.add_argument("--messidor", action="store_true", help="also save Messidor-2 predictions")
    ap.add_argument("--out", default="results")
    ap.add_argument("--drop-ckpt", action="store_true",
                    help="delete best_model.pt after its predictions are saved (saves disk; Grad-CAM needs the checkpoints)")
    a = ap.parse_args()
    if a.epochs:
        C.EPOCHS = a.epochs
    cfg = {"name": a.name, "backbone": a.backbone, "interaction": a.interaction, "bottleneck": a.bottleneck,
           "no_masks": a.no_masks, "no_hook": a.no_hook, "no_cbam": a.no_cbam}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Data-loading workers (the original config uses 0 for Windows). Images and masks are preloaded once in the
    # main process and shared with the workers by fork; augmentation is unchanged, only where it runs.
    if os.environ.get("QDR_WORKERS"):
        C.NUM_WORKERS = int(os.environ["QDR_WORKERS"])
    if os.environ.get("QDR_THREADS"):
        torch.set_num_threads(int(os.environ["QDR_THREADS"]))
    set_seed(a.seeds[0])
    loaders = get_loaders()          # images + cached masks preloaded once and shared by all seeds
    mess = messidor_loader() if a.messidor else None
    # Workers only where the augmentation is (training). Evaluation sets are small and need no workers;
    # keeping them in the main process saves memory when two runs share one machine.
    for dl in [loaders[1], loaders[2]] + ([mess] if mess is not None else []):
        dl.num_workers = 0
    os.makedirs(os.path.join(a.out, a.name), exist_ok=True)
    json.dump(cfg, open(os.path.join(a.out, a.name, "config.json"), "w"), indent=1)
    for s in a.seeds:
        out_dir = os.path.join(a.out, a.name, f"seed{s}")
        if os.path.exists(os.path.join(out_dir, "metrics.json")):          # finished in an earlier session
            print(f"[{a.name} seed {s}] already done - skipped")
            continue
        # the sampler draws from torch's global RNG, which set_seed() resets for every seed
        train_one(cfg, s, loaders, out_dir, device, mess)
        if a.drop_ckpt:
            os.remove(os.path.join(out_dir, "best_model.pt"))


if __name__ == "__main__":
    main()
