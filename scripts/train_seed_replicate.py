"""Seed replicate: retrain one task's ensemble with a different random seed,
then extract its train/val/test cache -- so every downstream evaluation can
be repeated across independently trained ensembles.

Only the training randomness changes (member initialisation, data order, and
for burn scars the bootstrap resample); the data split is held fixed and is
taken from the original seed-0 caches, never recomputed:
  - burn scars: the fixed-seed resplit (unchanged since the original run);
  - floods: the chip ids stored in the original U-Net cache. The continent
    classifier was fixed after those caches were made (data/sen1floods11.py),
    so recomputing the split now would give a different test set.

Prithvi has no seed replicates: it is a fixed published checkpoint.

Outputs go to <output-root>/<task>_seed<seed>/{checkpoints,cache}/. Members whose
checkpoint already exists are not retrained, so a deleted cache can be rebuilt
by inference only.

Not runnable in this sandbox -- run on the cluster, e.g.:
  python -m scripts.train_seed_replicate --task sen1floods11 --seed 1
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

SEED_STRIDE = 1000  # member m of replicate s uses seed s * SEED_STRIDE + m; seed 0 keeps the original member seeds


def member_seed(replicate_seed: int, member_idx: int) -> int:
    return replicate_seed * SEED_STRIDE + member_idx


def cached_chip_ids(cache_dir: str, split: str) -> list:
    with np.load(os.path.join(cache_dir, f"{split}.npz"), allow_pickle=True) as data:
        return [str(c) for c in data["chip_id"]]


def run_burn_scars(args, checkpoint_dir: str, cache_dir: str) -> None:
    from adapters.ssl4eo_vit import SSL4EOViTAdapter
    from data.burn_scars import HLSBurnScarsDataset, resplit
    from scripts.extract_burn_scars_cache import extract_split
    from scripts.train_burn_scars_ensemble import BATCH_SIZE, N_MEMBERS, _bootstrap_indices, _load_frozen_backbone, train_one_member

    splits = resplit(args.data_root, seed=0)
    reference = cached_chip_ids(args.reference_cache_dir, "test")
    if [chip_id for _, chip_id in splits["test"]] != reference:
        raise RuntimeError("burn-scars resplit no longer matches the reference cache")

    train_dataset = HLSBurnScarsDataset(args.data_root, splits["train"])
    backbone = _load_frozen_backbone(args.device)
    checkpoints = []
    for member_idx in range(N_MEMBERS):
        seed = member_seed(args.seed, member_idx)
        path = os.path.join(checkpoint_dir, f"decoder_member_{member_idx}.pt")
        if os.path.exists(path):  # trained earlier: rebuild the cache by inference only
            print(f"reusing {path}")
            checkpoints.append(path)
            continue
        torch.manual_seed(seed)
        print(f"training member {member_idx + 1}/{N_MEMBERS} (seed {seed})")
        loader = DataLoader(Subset(train_dataset, _bootstrap_indices(len(train_dataset), seed=seed)), batch_size=BATCH_SIZE, shuffle=True)
        decoder = train_one_member(backbone, loader, args.device)
        path = os.path.join(checkpoint_dir, f"decoder_member_{member_idx}.pt")
        torch.save(decoder.state_dict(), path)
        checkpoints.append(path)
    del backbone

    adapter = SSL4EOViTAdapter(backbone_checkpoint=None, decoder_checkpoints=checkpoints, device=args.device)
    for split, chip_ids in splits.items():
        extract_split(adapter, args.data_root, chip_ids, os.path.join(cache_dir, f"{split}.npz"))


def run_sen1floods11(args, checkpoint_dir: str, cache_dir: str) -> None:
    from adapters.unet import UNetAdapter
    from data.sen1floods11 import Sen1Floods11Dataset
    from scripts.extract_sen1floods11_cache import extract_split
    from scripts.train_sen1floods11_unet import BATCH_SIZE, N_MEMBERS, train_one_member

    splits = {split: cached_chip_ids(args.reference_cache_dir, split) for split in ("train", "val", "test")}
    train_loader = DataLoader(Sen1Floods11Dataset(args.data_root, splits["train"]), batch_size=BATCH_SIZE, shuffle=True)
    checkpoints = []
    for member_idx in range(N_MEMBERS):
        seed = member_seed(args.seed, member_idx)
        path = os.path.join(checkpoint_dir, f"unet_member_{member_idx}.pt")
        if os.path.exists(path):  # trained earlier: rebuild the cache by inference only
            print(f"reusing {path}")
            checkpoints.append(path)
            continue
        print(f"training member {member_idx + 1}/{N_MEMBERS} (seed {seed})")
        model = train_one_member(train_loader, args.device, seed=seed)  # seeds torch before init and shuffling
        path = os.path.join(checkpoint_dir, f"unet_member_{member_idx}.pt")
        torch.save(model.state_dict(), path)
        checkpoints.append(path)
        del model

    adapter = UNetAdapter(checkpoints=checkpoints, device=args.device)
    for split, chip_ids in splits.items():
        extract_split(adapter, args.data_root, chip_ids, os.path.join(cache_dir, f"{split}.npz"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["burn_scars", "sen1floods11"], required=True)
    parser.add_argument("--seed", type=int, required=True, help="replicate seed; >= 1 (seed 0 is the original run)")
    parser.add_argument("--data-root", default=None, help="defaults to data/<task>")
    parser.add_argument("--reference-cache-dir", default=None, help="original seed-0 cache that fixes the split")
    parser.add_argument("--output-root", default="outputs/seeds")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.seed < 1:
        parser.error("--seed must be >= 1; seed 0 is the original run")

    args.data_root = args.data_root or f"data/{args.task}"
    args.reference_cache_dir = args.reference_cache_dir or (
        "outputs/burn_scars_cache" if args.task == "burn_scars" else "outputs/sen1floods11_cache_unet"
    )
    run_dir = os.path.join(args.output_root, f"{args.task}_seed{args.seed}")
    checkpoint_dir, cache_dir = os.path.join(run_dir, "checkpoints"), os.path.join(run_dir, "cache")
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    if args.task == "burn_scars":
        run_burn_scars(args, checkpoint_dir, cache_dir)
    else:
        run_sen1floods11(args, checkpoint_dir, cache_dir)
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
