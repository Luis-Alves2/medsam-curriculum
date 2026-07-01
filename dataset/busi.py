import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from utils import random_click


class BUSI(Dataset):
    """
    Breast Ultrasound Images dataset (benign + malignant only).
    Normal cases are excluded as they have empty masks.
    Samples with _mask_1.png (secondary annotations, 2.2%) retain
    only the primary _mask.png annotation.

    Expected structure:
        data_path/busi/benign/benign (1).png
        data_path/busi/benign/benign (1)_mask.png
        data_path/busi/malignant/malignant (1).png
        data_path/busi/malignant/malignant (1)_mask.png
    """

    def __init__(self, args, data_path, transform=None, transform_msk=None,
                 mode='Training', prompt='click', plane=False):
        self.data_path = data_path
        self.mode = mode
        self.prompt = prompt
        self.img_size = args.image_size
        self.transform = transform
        self.transform_msk = transform_msk

        busi_root = os.path.join(data_path, 'busi')

        # Collect all benign + malignant samples
        samples = []
        for cls in ['benign', 'malignant']:
            cls_dir = os.path.join(busi_root, cls)
            for fname in sorted(os.listdir(cls_dir)):
                # Only process image files, skip masks
                if fname.endswith('.png') and '_mask' not in fname:
                    img_path  = os.path.join(cls_dir, fname)
                    # Primary mask: e.g. "benign (1)_mask.png"
                    mask_name = fname.replace('.png', '_mask.png')
                    mask_path = os.path.join(cls_dir, mask_name)
                    if os.path.exists(mask_path):
                        samples.append((img_path, mask_path, fname.split('.')[0]))

        # Sort for reproducibility, then split 80/10/10 with fixed seed
        samples = sorted(samples, key=lambda x: x[2])
        total     = len(samples)
        train_end = int(0.8 * total)
        val_end   = int(0.9 * total)

        if mode == 'Training':
            self.samples = samples[:train_end]
        elif mode == 'Test':
            self.samples = samples[val_end:]
        else:
            self.samples = samples[train_end:val_end]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        point_label = 1
        img_path, mask_path, name = self.samples[index]

        img  = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)

        if self.prompt == 'click':
            point_label, pt = random_click(np.array(mask) / 255, point_label)

        if self.transform:
            state = torch.get_rng_state()
            img = self.transform(img)
            torch.set_rng_state(state)
            if self.transform_msk:
                mask = self.transform_msk(mask).int()

        return {
            'image': img,
            'label': mask,
            'p_label': point_label,
            'pt': pt,
            'image_meta_dict': {'filename_or_obj': name},
        }
