"""Train CTLink: text-prompted fine-tuning of VoxTell v1.1 on ReXGroundingCT / ReXGroundingCTv2.

Each sample is one random finding of one scan -> one 3D crop (50% centred on the finding) with its binary target.
Loss: deep-supervised weighted BCE + soft Dice. Optimizer: AdamW, linear warmup then cosine decay. Single GPU or
DDP (torchrun). Checkpoints: checkpoint_latest.pth every epoch, checkpoint_epXXX.pth every --ckpt_every epochs.

CTLink recipe (validation model): see scripts/train_ctlink.sh."""
import argparse, contextlib, datetime, json, math, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler, WeightedRandomSampler
from ctlink.data import build_index, CropDataset, load_config, load_embeddings, is_nonfocal
from ctlink.embed_text import embed_sentences, save_bank
from ctlink.model import build_voxtell

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--run_name", required=True); p.add_argument("--out_root", default="runs")
p.add_argument("--sources", default="v1_train_corrected,v2_train", help="comma list of sources in configs/sources.json")
p.add_argument("--source_weights", default="", help="per-source sampling weight, e.g. v1_train_corrected=1,v2_train=3")
p.add_argument("--embeddings", required=True, help="sentence-embedding cache (npz); missing sentences are embedded and added")
p.add_argument("--val_source", default="", help="optional health-check source (scored with the official evaluator)")
p.add_argument("--val_cases", type=int, default=50); p.add_argument("--val_every", type=int, default=50)
p.add_argument("--epochs", type=int, default=300); p.add_argument("--iters_per_epoch", type=int, default=250)
p.add_argument("--batch_size", type=int, default=2); p.add_argument("--grad_accum", type=int, default=1)
p.add_argument("--lr", type=float, default=1e-5); p.add_argument("--wd", type=float, default=1e-5)
p.add_argument("--warmup_iters", type=int, default=500); p.add_argument("--const_lr", action="store_true")
p.add_argument("--p_fg", type=float, default=0.5); p.add_argument("--neg_weight_partial", type=float, default=0.3)
p.add_argument("--patch", default="192,256,256", help="input crop z,y,x")
p.add_argument("--category_weights", default="", help="finding sampling weights by main category, e.g. 1=3 (non-focal 3x)")
p.add_argument("--drop_nonfocal_sources", default="", help="comma list of sources whose non-focal findings are left out")
p.add_argument("--init_from", default="", help="CTLink checkpoint to start from (continued training / fine-tuning)")
p.add_argument("--ckpt_every", type=int, default=20); p.add_argument("--workers", type=int, default=12)
p.add_argument("--prefetch", type=int, default=4); p.add_argument("--seed", type=int, default=0)
p.add_argument("--resume", action="store_true"); p.add_argument("--max_train_cases", type=int, default=0, help="debug")
args = p.parse_args()

WORLD = int(os.environ.get("WORLD_SIZE", "1")); RANK = int(os.environ.get("RANK", "0")); LOCAL = int(os.environ.get("LOCAL_RANK", "0"))
DDP = WORLD > 1; MAIN = RANK == 0
if DDP:
    import torch.distributed as dist
    torch.cuda.set_device(LOCAL)
    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=3))
run_dir = f"{args.out_root}/{args.run_name}"; os.makedirs(run_dir, exist_ok=True)
logf = open(f"{run_dir}/log.txt", "a") if MAIN else None


def log(*a):
    if MAIN:
        s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()


log(f"=== {time.ctime()} args: {json.dumps(vars(args))}" + (f" | DDP world size {WORLD}" if DDP else ""))
SEED = args.seed + 1000 * RANK
torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
dev = torch.device("cuda", LOCAL)
PATCH = tuple(int(v) for v in args.patch.split(","))

# ---- data
cfg = load_config()
emb = load_embeddings(args.embeddings) if os.path.exists(args.embeddings) else {}
train_recs = build_index(args.sources.split(","), config=cfg)
if args.drop_nonfocal_sources:
    drop = set(args.drop_nonfocal_sources.split(",")); kept = []
    for r in train_recs:
        if r["source"] in drop:
            r["findings"] = {k: v for k, v in r["findings"].items() if not is_nonfocal(r["categories"].get(str(k), ""))}
            if not r["findings"]:
                continue
        kept.append(r)
    train_recs = kept
if args.max_train_cases:
    train_recs = train_recs[: args.max_train_cases]
val_recs = build_index([args.val_source], config=cfg)[: args.val_cases] if args.val_source else []
log(f"train scans {len(train_recs)} ({sum(len(r['findings']) for r in train_recs)} findings) | val scans {len(val_recs)}")
missing = {r["findings"][f].lower() for r in train_recs + val_recs for f in r["findings"]} - set(emb)
if missing:
    log(f"{len(missing)} sentences without cached embeddings; computing them")
    emb = embed_sentences(missing, device=dev, bank=emb, log=log)
    if MAIN:
        save_bank(emb, args.embeddings)
    if DDP:
        dist.barrier()
cw = {k: float(v) for k, v in (kv.split("=") for kv in args.category_weights.split(","))} if args.category_weights else None
ds = CropDataset(train_recs, emb, patch=PATCH, p_fg=args.p_fg, neg_weight_partial=args.neg_weight_partial, seed=SEED,
                 category_weights=cw)


def _worker_init(wid):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = random.Random(SEED * 100 + wid + 7919 * int(torch.initial_seed() % 100000))
    np.random.seed((SEED * 100 + wid) % 2**32)


n_samples = args.iters_per_epoch * args.batch_size * args.grad_accum
if args.source_weights:
    sw = {k: float(v) for k, v in (kv.split("=") for kv in args.source_weights.split(","))}
    wts = [sw.get(r["source"], 1.0) for r in train_recs]
    sampler = WeightedRandomSampler(wts, num_samples=n_samples, replacement=True)
else:
    sampler = RandomSampler(ds, replacement=True, num_samples=n_samples)
dl = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers, worker_init_fn=_worker_init,
                pin_memory=True, persistent_workers=True, prefetch_factor=args.prefetch, drop_last=True)

# ---- model / optimizer
model, _ = build_voxtell(deep_supervision=True, patch=PATCH)
if args.init_from:
    sd0 = torch.load(args.init_from, map_location="cpu", weights_only=False)["network_weights"]; cur = model.state_dict()
    skipped = [k for k in sd0 if k in cur and sd0[k].shape != cur[k].shape]
    assert all("pos_embed" in k for k in skipped), f"shape mismatch beyond the positional encoding: {skipped}"
    for k in skipped:
        sd0.pop(k)
    model.load_state_dict(sd0, strict=not skipped); log(f"initialised from {args.init_from}"); del sd0
model.to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.99))
total_iters = args.epochs * args.iters_per_epoch


def lr_at(it):
    if it < args.warmup_iters:
        return args.lr * (it + 1) / args.warmup_iters
    if args.const_lr:
        return args.lr
    t = (it - args.warmup_iters) / max(total_iters - args.warmup_iters, 1)
    return args.lr * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


start_epoch, best = 0, -1.0
ck_latest = f"{run_dir}/checkpoint_latest.pth"
if args.resume and os.path.exists(ck_latest):
    ck = torch.load(ck_latest, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["network_weights"]); opt.load_state_dict(ck["optimizer"])
    start_epoch, best = ck["epoch"] + 1, ck.get("best", -1.0); log(f"resumed from epoch {ck['epoch']}")

net = model
if DDP:
    # parameters the loss never reaches get no gradient (AdamW skips them in single-GPU training too); freeze them so
    # DDP does not wait for them
    b0 = torch.utils.data.default_collate([ds[0]])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o0 = net(b0["image"].to(dev), b0["text"].unsqueeze(1).to(dev))
    sum(o.float().mean() for o in o0).backward()
    unused = [n for n, p_ in net.named_parameters() if p_.requires_grad and p_.grad is None]
    for n, p_ in net.named_parameters():
        if n in unused:
            p_.requires_grad_(False)
    net.zero_grad(set_to_none=True); del b0, o0; torch.cuda.empty_cache()
    from torch.nn.parallel import DistributedDataParallel
    model = DistributedDataParallel(net, device_ids=[LOCAL], output_device=LOCAL, gradient_as_bucket_view=True)


def ds_loss(outputs, target, weight):
    """outputs: list of (B,1,...) logits, highest resolution first. Weighted BCE + weighted soft Dice per scale."""
    ws = [0.5 ** i for i in range(len(outputs))]; ws = [w / sum(ws) for w in ws]
    total = 0.0; parts = {}
    for i, (o, w) in enumerate(zip(outputs, ws)):
        if o.shape[2:] != target.shape[2:]:
            t = F.interpolate(target, size=o.shape[2:], mode="nearest"); m = F.interpolate(weight, size=o.shape[2:], mode="nearest")
        else:
            t, m = target, weight
        o = o.float()
        bce = (F.binary_cross_entropy_with_logits(o, t, reduction="none") * m).sum() / m.sum().clamp_min(1)
        pr = torch.sigmoid(o)
        inter = (pr * t * m).sum(dim=(1, 2, 3, 4)); den = ((pr + t) * m).sum(dim=(1, 2, 3, 4))
        dice = 1 - ((2 * inter + 1) / (den + 1)).mean()
        total = total + w * (bce + dice)
        if i == 0:
            parts = {"bce": bce.item(), "dice": dice.item()}
    return total, parts


@torch.no_grad()
def health_check(epoch):
    """Score the current weights on --val_source (threshold 0.5, no post-processing) with the official evaluator."""
    import nibabel as nib
    from ctlink.inference import make_predictor, predict_probs
    from ctlink.evaluate import write_gt, score_dir
    net.eval(); net.deep_supervision = False
    pred = make_predictor(device=dev); pred.network = None; torch.cuda.empty_cache()
    gt = f"{run_dir}/val_gt"; write_gt(val_recs, gt)
    out = f"{run_dir}/val_pred_ep{epoch:03d}"; os.makedirs(out, exist_ok=True)
    for r in val_recs:
        keys = sorted(r["findings"])
        pr = predict_probs(pred, [(net, PATCH)], r["ct"], [r["findings"][k] for k in keys], embeddings=emb)
        nib.save(nib.Nifti1Image((pr > 128).astype(np.uint8), np.eye(4)), f"{out}/{r['name']}")
    s = score_dir(gt, out, global_only=True)
    for f in os.listdir(out):
        if f.endswith(".nii.gz"):
            os.remove(f"{out}/{f}")
    net.deep_supervision = True; net.train(); del pred; torch.cuda.empty_cache()
    log(f"  health check epoch {epoch}: hit rate {s['hit_rate']:.3f}, Dice {s['mean_global_dice_per_case']:.4f}")
    with open(f"{run_dir}/val_history.jsonl", "a") as fh:
        fh.write(json.dumps({"epoch": epoch, **s}) + "\n")
    return s["hit_rate"]


# ---- train
it = start_epoch * args.iters_per_epoch
model.train()
for epoch in range(start_epoch, args.epochs):
    t0 = time.time(); agg = {"loss": 0.0, "bce": 0.0, "dice": 0.0}; n = 0
    opt.zero_grad(set_to_none=True)
    for step, batch in enumerate(dl):
        x = batch["image"].to(dev, non_blocking=True); y = batch["target"].to(dev, non_blocking=True)
        w = batch["weight"].unsqueeze(1).to(dev, non_blocking=True); e = batch["text"].unsqueeze(1).to(dev)   # (B,1,2560)
        sync = (step + 1) % args.grad_accum == 0
        with (model.no_sync() if (DDP and not sync) else contextlib.nullcontext()):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs = model(x, e)
            loss, parts = ds_loss(outs, y, w)
            (loss / args.grad_accum).backward()
        if sync:
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            opt.step(); opt.zero_grad(set_to_none=True); it += 1
        agg["loss"] += loss.item(); agg["bce"] += parts["bce"]; agg["dice"] += parts["dice"]; n += 1
        if not math.isfinite(loss.item()):
            log("non-finite loss; abort"); sys.exit(1)
    log(f"epoch {epoch} it {it} lr {lr_at(it):.2e} loss {agg['loss']/n:.4f} bce {agg['bce']/n:.4f} dice {agg['dice']/n:.4f} | {time.time()-t0:.0f}s")
    if MAIN:
        state = {"network_weights": net.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "best": best, "args": vars(args), "patch": list(PATCH)}
        torch.save(state, ck_latest)
        if args.ckpt_every and (epoch + 1) % args.ckpt_every == 0:
            torch.save({"network_weights": net.state_dict(), "epoch": epoch, "args": vars(args), "patch": list(PATCH)}, f"{run_dir}/checkpoint_ep{epoch:03d}.pth")
        if val_recs and ((epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs):
            score = health_check(epoch)
            if score > best:
                best = score; state["best"] = best; torch.save(state, f"{run_dir}/checkpoint_best.pth")
    if DDP:
        dist.barrier()
log("done")
if DDP:
    dist.destroy_process_group()
