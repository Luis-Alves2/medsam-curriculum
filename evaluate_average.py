# evaluate_average.py
"""
Runs inference multiple times and averages results to account for
random click prompt variability.

Usage:
    cd ~/Desktop/Medical-SAM-Adapter
    python3 evaluate_average.py

Results saved to results/ablation_results_averaged.csv
"""

import os
import csv
import torch
import numpy as np
import torchvision.transforms as transforms

from utils import eval_seg as _eval_seg

from tqdm import tqdm

import cfg
from utils import get_network
from dataset.isic2018 import ISIC2018
from dataset.kvasir import KvasirSEG
from dataset.cvc_clinicdb import CVCClinicDB
from dataset.busi import BUSI

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
N_RUNS = 5  # number of inference runs to average
THRESHOLD = (0.1, 0.3, 0.5, 0.7, 0.9)

EXPERIMENTS = [
    # --- ISIC 2018 ---
    {
        'name':    'Baseline',
        'dataset': 'isic2018',
        'ckpt':    'logs/baseline_isic2018_2026_04_26_19_23_37/Model/best_dice_checkpoint.pth',
    },
    {
        'name':    'DCL Loss',
        'dataset': 'isic2018',
        'ckpt':    'logs/dcl_loss_isic2018_vBash_2026_05_18_03_38_41/Model/best_dice_checkpoint.pth',
    },
    {
        'name':    'DCL Sampling',
        'dataset': 'isic2018',
        'ckpt':    'logs/dcl_sampling_isic2018_vBash_2026_05_18_10_54_18/Model/best_dice_checkpoint.pth',
    },
    {
        'name':    'DCL Full',
        'dataset': 'isic2018',
        'ckpt':    'logs/dcl_full_isic2018_vBash_2026_05_18_18_13_00/Model/best_dice_checkpoint.pth',
    },
    {
        'name':    'DCL Sampling + EMA',
        'dataset': 'isic2018',
        'ckpt':    'logs/dcl_sampling_isic_ema03_2026_05_22_17_22_59/Model/best_dice_checkpoint.pth',
    },
    # --- Kvasir-SEG ---
    {
        'name':    'Baseline',
        'dataset': 'kvasir',
        'ckpt':    'logs/baseline_kvasir_fixed_2026_05_20_20_52_35/Model/best_dice_checkpoint.pth',
    },
    {
        'name':    'DCL Loss',
        'dataset': 'kvasir',
        'ckpt':    'logs/dcl_loss_kvasir_vBash_2026_05_19_19_15_59/Model/best_dice_checkpoint.pth',
    },
    {
        'name':    'DCL Sampling',
        'dataset': 'kvasir',
        'ckpt':    'logs/dcl_sampling_kvasir_vBash_2026_05_19_21_54_32/Model/best_dice_checkpoint.pth',
    },
    {
        'name':    'DCL Full',
        'dataset': 'kvasir',
        'ckpt':    'logs/dcl_full_kvasir_vBash_2026_05_20_00_32_37/Model/best_dice_checkpoint.pth',
    },
    # --- CVC-ClinicDB ---
    {
        'name':    'Baseline',
        'dataset': 'cvc',
        'ckpt':    'logs/baseline_cvc_2026_06_12_13_51_52/Model/best_dice_checkpoint.pth',
    },
    {
        'name':    'DCL Loss',
        'dataset': 'cvc',
        'ckpt':    'logs/dcl_loss_cvc_2026_06_12_15_28_56/Model/best_dice_checkpoint.pth',
    },
    {
        'name':    'DCL Sampling',
        'dataset': 'cvc',
        'ckpt':    'logs/dcl_sampling_cvc_2026_06_12_17_06_57/Model/best_dice_checkpoint.pth',
    },
    {
        'name':    'DCL Full',
        'dataset': 'cvc',
        'ckpt':    'logs/dcl_full_cvc_2026_06_12_18_44_36/Model/best_dice_checkpoint.pth',
    },
    # --- BUSI ---
    {
        'name':    'Baseline',
        'dataset': 'busi',
        'ckpt':    'logs/baseline_busi_2026_06_12_20_22_28/Model/best_dice_checkpoint.pth',
    },
    {
        'name':    'DCL Loss',
        'dataset': 'busi',
        'ckpt':    'logs/dcl_loss_busi_2026_06_12_22_04_52/Model/best_dice_checkpoint.pth',
    },
    {
        'name':    'DCL Sampling',
        'dataset': 'busi',
        'ckpt':    'logs/dcl_sampling_busi_2026_06_12_23_48_22/Model/best_dice_checkpoint.pth',
    },
    {
        'name':    'DCL Full',
        'dataset': 'busi',
        'ckpt':    'logs/dcl_full_busi_2026_06_13_01_31_25/Model/best_dice_checkpoint.pth',
    },
]

ZERO_SHOT = {
    'isic2018': {'dice': 0.4699, 'iou': 0.3849},
    'kvasir':   {'dice': 0.2749, 'iou': 0.2011},
}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def dice_score(pred, target):
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    return (2. * intersection / (pred.sum() + target.sum() + 1e-8)).item()


def iou_score(pred, target):
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection / (union + 1e-8)).item()


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def get_test_dataset(dataset_name, args):
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x * 255)
    ])
    transform_msk = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
    if dataset_name == 'isic2018':
        return ISIC2018(args, 'data', transform=transform,
                        transform_msk=transform_msk, mode='Test')
    elif dataset_name == 'kvasir':
        return KvasirSEG(args, 'data', transform=transform,
                         transform_msk=transform_msk, mode='Test')
    elif dataset_name == 'cvc':
        return CVCClinicDB(args, 'data', transform=transform,
                           transform_msk=transform_msk, mode='Test')
    elif dataset_name == 'busi':
        return BUSI(args, 'data', transform=transform,
                    transform_msk=transform_msk, mode='Test')
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


# ---------------------------------------------------------------------------
# Single inference run
# ---------------------------------------------------------------------------

def run_once(net, dataset, device):
    results = []
    net.eval()
    with torch.no_grad():
        for i in range(len(dataset)):
            sample  = dataset[i]
            img     = sample['image'].unsqueeze(0).to(device)
            #mask    = sample['label'].float()
            mask    = sample['label'].float().unsqueeze(0).to(device)  # [1,1,H,W]
            pt      = sample['pt']
            p_label = sample['p_label']

            pt_tensor = torch.tensor(pt).unsqueeze(0).unsqueeze(0).to(device)
            pl_tensor = torch.tensor([p_label]).unsqueeze(0).to(device)

            #imgs    = img / 255.0
            imgs = net.preprocess(img)
            img_emb = net.image_encoder(imgs)
            sparse, dense = net.prompt_encoder(
                points=(pt_tensor, pl_tensor),
                boxes=None, masks=None
            )
            pred, _ = net.mask_decoder(
                image_embeddings=img_emb,
                image_pe=net.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=False,
            )
            
            
#            pred = torch.sigmoid(pred).squeeze().cpu()
#            pred = torch.nn.functional.interpolate(
#                pred.unsqueeze(0).unsqueeze(0),
#                size=(256, 256), mode='bilinear', align_corners=False,
#            ).squeeze()

#            mask_sq = mask.squeeze()
#            results.append({
#                'dice': dice_score(pred, mask_sq),
#                'iou':  iou_score(pred, mask_sq),
#            })

            pred = torch.nn.functional.interpolate(
                pred, size=(256, 256), mode='bilinear', align_corners=False
            )
            
            # pred is raw logits [1,1,256,256], mask is [1,1,256,256]
            # eval_seg applies sigmoid internally
            eiou, edice = _eval_seg(pred, mask, THRESHOLD)

            results.append({'dice': edice, 'iou': eiou})

    return results


def compute_metrics(results):
    dices = np.array([r['dice'] for r in results])
    ious  = np.array([r['iou']  for r in results])
    threshold = np.percentile(dices, 25)
    hard_mask = dices <= threshold
    return {
        'global_dice': float(np.mean(dices)),
        'global_iou':  float(np.mean(ious)),
        'hard_dice':   float(np.mean(dices[hard_mask])),
        'hard_iou':    float(np.mean(ious[hard_mask])),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = cfg.parse_args()
    args.image_size       = 256
    args.out_size         = 256
    args.sam_ckpt         = 'checkpoints/sam_vit_b_01ec64.pth'
    args.distributed      = 'none'
    args.thd              = False
    args.chunk            = None
    args.num_sample       = 4
    args.roi_size         = 96
    args.evl_chunk        = None
    args.mid_dim          = None
    args.multimask_output = 1

    device = torch.device('cuda', 0)
    os.makedirs('results', exist_ok=True)

    all_rows = []

    # Zero-shot rows
    for dataset_name, zs in ZERO_SHOT.items():
        all_rows.append({
            'dataset':     dataset_name,
            'method':      'SAM Zero-Shot (proxy)',
            'global_dice': zs['dice'],
            'global_iou':  zs['iou'],
            'hard_dice':   'N/A',
            'hard_iou':    'N/A',
            'global_dice_std': 'N/A',
            'hard_dice_std':   'N/A',
        })

    for exp in EXPERIMENTS:
        print(f"\n{'='*60}")
        print(f"  {exp['name']} — {exp['dataset'].upper()} ({N_RUNS} runs)")
        print(f"{'='*60}")

        if not os.path.exists(exp['ckpt']):
            print(f"  WARNING: checkpoint not found, skipping.")
            continue

        args.dataset = exp['dataset']
        net = get_network(args, 'sam', use_gpu=True,
                          gpu_device=device, distribution='none')
        print(f"  Loading checkpoint: {exp['ckpt']}", flush=True)
        checkpoint = torch.load(exp['ckpt'], map_location='cpu', weights_only=False)
        #checkpoint = torch.load(exp['ckpt'], map_location=device, weights_only=False)
        print(f"  Checkpoint loaded, applying state dict...", flush=True)
        state_dict = checkpoint.get('state_dict', checkpoint)
        
        net.load_state_dict(state_dict, strict=False)
        print(f"  State dict applied.", flush=True)

        # Accumulate metrics across runs
        run_metrics = {
            'global_dice': [], 'global_iou': [],
            'hard_dice':   [], 'hard_iou':   [],
        }

        for run in range(N_RUNS):
            # Re-instantiate dataset each run so click prompts are re-sampled
            print(f"  Instantiating dataset for run {run+1}...", flush=True)
            dataset = get_test_dataset(exp['dataset'], args)
            print(f"  Dataset ready ({len(dataset)} samples), running inference...", flush=True)
            
            results = run_once(net, dataset, device)
            print(f"  Inference done.", flush=True)
            m = compute_metrics(results)
            for k in run_metrics:
                run_metrics[k].append(m[k])
            print(f"  Run {run+1}/{N_RUNS}: "
                  f"G-Dice={m['global_dice']:.4f} "
                  f"H-Dice={m['hard_dice']:.4f}")

        # Average and std
        avg = {k: float(np.mean(v)) for k, v in run_metrics.items()}
        std = {k: float(np.std(v))  for k, v in run_metrics.items()}

        print(f"\n  AVERAGE ({N_RUNS} runs):")
        print(f"  Global — Dice: {avg['global_dice']:.4f} ± {std['global_dice']:.4f} "
              f"| IoU: {avg['global_iou']:.4f} ± {std['global_iou']:.4f}")
        print(f"  Hard Q — Dice: {avg['hard_dice']:.4f} ± {std['hard_dice']:.4f} "
              f"| IoU: {avg['hard_iou']:.4f} ± {std['hard_iou']:.4f}")

        all_rows.append({
            'dataset':         exp['dataset'],
            'method':          exp['name'],
            'global_dice':     round(avg['global_dice'], 4),
            'global_iou':      round(avg['global_iou'],  4),
            'hard_dice':       round(avg['hard_dice'],   4),
            'hard_iou':        round(avg['hard_iou'],    4),
            'global_dice_std': round(std['global_dice'], 4),
            'hard_dice_std':   round(std['hard_dice'],   4),
        })

        del net
        torch.cuda.empty_cache()

    # Save CSV
    fieldnames = ['dataset', 'method', 'global_dice', 'global_iou',
                  'hard_dice', 'hard_iou', 'global_dice_std', 'hard_dice_std']
    csv_path = 'results/ablation_results_averaged.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    # Pretty print
    print("\n" + "="*80)
    print(f"{'Dataset':<12} {'Method':<25} {'G-Dice':>8} {'±':>6} {'H-Dice':>8} {'±':>6}")
    print("="*80)
    for row in all_rows:
        print(f"{row['dataset']:<12} {row['method']:<25} "
              f"{str(row['global_dice']):>8} {str(row.get('global_dice_std', '')):>6} "
              f"{str(row['hard_dice']):>8} {str(row.get('hard_dice_std', '')):>6}")
    print("="*80)
    print(f"\nResults saved to {csv_path}")


if __name__ == '__main__':
    main()
