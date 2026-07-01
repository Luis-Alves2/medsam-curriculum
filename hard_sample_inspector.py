import os
import shutil
import torch
import numpy as np

# Config

CHECKPOINTS = {
    'dcl_loss':     'logs/dcl_loss_kvasir_vBash_2026_05_19_19_15_59/Model/best_dice_checkpoint.pth',
    'dcl_sampling': 'logs/dcl_sampling_kvasir_vBash_2026_05_19_21_54_32/Model/best_dice_checkpoint.pth',
    'dcl_full':     'logs/dcl_full_kvasir_vBash_2026_05_20_00_32_37/Model/best_dice_checkpoint.pth',
}

IMAGE_DIR = 'data/kvasir/images'

OUTPUT_DIR = 'hard_samples'
TOP_PERCENT = 0.25  # top 25% hardest


def inspect(ckpt_name, ckpt_path):
    print(f"\n{'='*60}")
    print(f"  {ckpt_name}")
    print(f"{'='*60}")

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cur = ckpt['curriculum']

    filenames = cur['filenames']        # list of stem names e.g. 'cju0roawvklv30799j4n5efmy'
    scores    = cur['scores']           # numpy array (N,)
    epoch     = ckpt.get('epoch', '?')

    n = len(filenames)
    n_hard = int(n * TOP_PERCENT)
    threshold = np.percentile(scores, 100 - TOP_PERCENT * 100)

    # Sort by score descending
    ranked_idx = np.argsort(scores)[::-1]
    hard_idx   = ranked_idx[:n_hard]

    print(f"  Total training samples: {n}")
    print(f"  Hard quartile size:     {n_hard}")
    print(f"  Score threshold:        {threshold:.4f}")
    print(f"  Score range:            {scores.min():.4f} — {scores.max():.4f}")
    print(f"  Checkpoint epoch:       {epoch}")

    # Output folder per checkpoint
    out_dir = os.path.join(OUTPUT_DIR, ckpt_name)
    os.makedirs(out_dir, exist_ok=True)

    # Save report
    report_path = os.path.join(out_dir, 'report.txt')
    not_found = []

    with open(report_path, 'w') as f:
        f.write(f"Hard samples report — {ckpt_name}\n")
        f.write(f"Epoch: {epoch} | Threshold: {threshold:.4f}\n")
        f.write(f"{'Rank':<6} {'Score':<10} {'Filename'}\n")
        f.write("-" * 50 + "\n")

        for rank, idx in enumerate(hard_idx):
            fname = filenames[idx]
            score = float(scores[idx])
            f.write(f"{rank+1:<6} {score:<10.4f} {fname}\n")

            found = False
            for ext in ['.jpg', '.jpeg', '.png']:
                src = os.path.join(IMAGE_DIR, fname + ext)
                if os.path.exists(src):
                    dst = os.path.join(out_dir, f"rank{rank+1:03d}_score{score:.3f}_{fname}{ext}")
                    shutil.copy2(src, dst)
                    found = True
                    break
            if not found:
                not_found.append(fname)

    print(f"  Report saved: {report_path}")
    print(f"  Images copied: {n_hard - len(not_found)}/{n_hard}")
    if not_found:
        print(f"  WARNING: {len(not_found)} images not found in {IMAGE_DIR}")
        print(f"  First few missing: {not_found[:3]}")

    # Print top 10 hardest
    print(f"\n  Top 10 hardest samples:")
    for rank, idx in enumerate(hard_idx[:10]):
        print(f"    {rank+1:>3}. score={scores[idx]:.4f}  {filenames[idx]}")

    hard_scores = scores[hard_idx]
    easy_scores = scores[ranked_idx[n_hard:]]
    print(f"\n  Hard quartile score stats:")
    print(f"    mean={hard_scores.mean():.4f}  std={hard_scores.std():.4f}  "
          f"min={hard_scores.min():.4f}  max={hard_scores.max():.4f}")
    print(f"  Easy samples score stats:")
    print(f"    mean={easy_scores.mean():.4f}  std={easy_scores.std():.4f}  "
          f"min={easy_scores.min():.4f}  max={easy_scores.max():.4f}")

    return [filenames[i] for i in hard_idx]


def compare_overlap(hard_per_ckpt):
    print(f"\n{'='*60}")
    print("  Hard sample overlap across DCL configurations")
    print(f"{'='*60}")

    names = list(hard_per_ckpt.keys())
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            a = set(hard_per_ckpt[names[i]])
            b = set(hard_per_ckpt[names[j]])
            overlap = len(a & b)
            total   = len(a | b)
            print(f"  {names[i]} ∩ {names[j]}: {overlap}/{len(a)} samples in common "
                  f"({100*overlap/len(a):.1f}%)")


if __name__ == '__main__':
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    hard_per_ckpt = {}
    for ckpt_name, ckpt_path in CHECKPOINTS.items():
        if not os.path.exists(ckpt_path):
            print(f"WARNING: checkpoint not found: {ckpt_path}")
            continue
        hard_per_ckpt[ckpt_name] = inspect(ckpt_name, ckpt_path)

    if len(hard_per_ckpt) > 1:
        compare_overlap(hard_per_ckpt)

    print(f"\nDone. Images saved to: {OUTPUT_DIR}/")
    print("Open the folders and inspect manually for artifacts, noisy masks, or low-quality images.")
