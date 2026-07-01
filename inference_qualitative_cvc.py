import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm

import cfg
from utils import get_network
from dataset.cvc_clinicdb import CVCClinicDB

def dice_score(pred, target):
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    return (2. * intersection / (pred.sum() + target.sum() + 1e-8)).item()

def run_inference():
    args = cfg.parse_args()
    args.image_size = 256
    args.out_size = 256
    args.sam_ckpt = 'checkpoints/sam_vit_b_01ec64.pth'

    checkpoint_path = '/medsam_logs/baseline_cvc_2026_06_12_13_51_52/Model/best_dice_checkpoint.pth'

    GPUdevice = torch.device('cuda', 0)
    net = get_network(args, args.net, use_gpu=True, gpu_device=GPUdevice, distribution='none')

    checkpoint = torch.load(checkpoint_path, map_location=GPUdevice)
    state_dict = checkpoint.get('state_dict', checkpoint)
    net.load_state_dict(state_dict, strict=False)
    net.eval()
    print("Model loaded.")

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x * 255)
    ])
    transform_msk = transforms.Compose([
        transforms.Resize((256, 256), interpolation=Image.NEAREST),
        transforms.ToTensor(),
    ])

    dataset = CVCClinicDB(args, 'data', transform=transform,
                          transform_msk=transform_msk, mode='Test')
    print(f"Test set size: {len(dataset)}")

    results = []

    with torch.no_grad():
        for i in tqdm(range(len(dataset))):
            sample = dataset[i]
            img = sample['image'].unsqueeze(0).to(GPUdevice)
            mask = sample['label'].float()
            pt = sample['pt']
            p_label = sample['p_label']
            name = sample['image_meta_dict']['filename_or_obj']

            pt_tensor = torch.tensor(pt).unsqueeze(0).unsqueeze(0).to(GPUdevice)
            pl_tensor = torch.tensor([p_label]).unsqueeze(0).to(GPUdevice)

            imgs = img / 255.0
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
                multimask_output=False
            )
            pred = torch.sigmoid(pred).squeeze().cpu()
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(0).unsqueeze(0),
                size=(256, 256),
                mode='bilinear',
                align_corners=False
            ).squeeze()

            dice = dice_score(pred, mask.squeeze())
            results.append({
                'name': name,
                'dice': dice,
                'img': sample['image'].cpu(),
                'mask': mask.squeeze().cpu(),
                'pred': pred,
                'pt': pt
            })

    results.sort(key=lambda x: x['dice'])

    print(f"\nHardest case:  {results[0]['name']} — Dice: {results[0]['dice']:.4f}")
    print(f"Easiest case:  {results[-1]['name']} — Dice: {results[-1]['dice']:.4f}")
    print(f"Median case:   {results[len(results)//2]['name']} — Dice: {results[len(results)//2]['dice']:.4f}")

    os.makedirs('figures', exist_ok=True)
    cases = [
        (results[0],              'Hard Case (Lowest Dice)',  'cvc_qualitative_hard'),
        (results[len(results)//2], 'Median Case',             'cvc_qualitative_median'),
        (results[-1],             'Easy Case (Highest Dice)', 'cvc_qualitative_easy'),
    ]

    for r, title, fname in cases:
        fig = plt.figure(figsize=(10, 4))
        gs = gridspec.GridSpec(1, 3, figure=fig)

        img_np = r['img'].permute(1,2,0).numpy() / 255.0
        img_np = np.clip(img_np, 0, 1)

        ax1 = fig.add_subplot(gs[0])
        ax1.imshow(img_np)
        ax1.set_title('Input Image', fontsize=11)
        ax1.axis('off')

        ax2 = fig.add_subplot(gs[1])
        ax2.imshow(r['mask'].numpy(), cmap='gray')
        ax2.set_title('Ground Truth', fontsize=11)
        ax2.axis('off')

        ax3 = fig.add_subplot(gs[2])
        ax3.imshow(r['pred'].numpy(), cmap='gray')
        ax3.set_title(f"Prediction\nDice: {r['dice']:.4f}", fontsize=11)
        ax3.axis('off')

        fig.suptitle(title, fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'figures/{fname}.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: figures/{fname}.png")

    # Combined 3-row figure for the paper
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    col_labels = ['Input Image', 'Ground Truth', 'Prediction']

    for row_idx, (r, label, _) in enumerate(cases):
        img_np = r['img'].permute(1,2,0).numpy() / 255.0
        img_np = np.clip(img_np, 0, 1)
        axes[row_idx][0].imshow(img_np)
        axes[row_idx][1].imshow(r['mask'].numpy(), cmap='gray')
        axes[row_idx][2].imshow(r['pred'].numpy(), cmap='gray')
        axes[row_idx][0].set_ylabel(f"{label}\nDice: {r['dice']:.4f}",
                                     fontsize=10, fontweight='bold')
        for ax in axes[row_idx]:
            ax.axis('off')

    for col_idx, label in enumerate(col_labels):
        axes[0][col_idx].set_title(label, fontsize=12, fontweight='bold')

    plt.suptitle('Med-SA Baseline — CVC-ClinicDB Qualitative Results',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('figures/cvc_qualitative_combined.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\nSaved: figures/cvc_qualitative_combined.png")

if __name__ == '__main__':
    run_inference()
