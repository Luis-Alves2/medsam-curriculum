import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from utils import random_click


class ISIC2018(Dataset):
    def __init__(self, args, data_path, transform=None, transform_msk=None, mode='Training', prompt='click', plane=False):
        self.data_path = data_path
        self.mode = mode
        self.prompt = prompt
        self.img_size = args.image_size
        self.transform = transform
        self.transform_msk = transform_msk

        # Images and masks live in isic/images and isic/masks
        img_dir = os.path.join(data_path, 'isic', 'images')
        msk_dir = os.path.join(data_path, 'isic', 'masks')

        # Get all image filenames and sort for reproducibility
        all_images = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])
        total = len(all_images)

        # Fixed 80/10/10 split
        train_end = int(0.8 * total)
        val_end   = int(0.9 * total)

        if mode == 'Training':
            self.image_files = all_images[:train_end]
        elif mode == 'Test':
            self.image_files = all_images[val_end:]
        else:  # Validation
            self.image_files = all_images[train_end:val_end]

        self.img_dir = img_dir
        self.msk_dir = msk_dir

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        point_label = 1
        img_name = self.image_files[index]

        # Mask filename: ISIC_XXXXXXX_segmentation.png
        mask_name = img_name.replace('.jpg', '_segmentation.png')

        img  = Image.open(os.path.join(self.img_dir, img_name)).convert('RGB')
        mask = Image.open(os.path.join(self.msk_dir, mask_name)).convert('L')

        newsize = (self.img_size, self.img_size)
        mask = mask.resize(newsize)

        if self.prompt == 'click':
            point_label, pt = random_click(np.array(mask) / 255, point_label)

        if self.transform:
            state = torch.get_rng_state()
            img = self.transform(img)
            torch.set_rng_state(state)
            if self.transform_msk:
                mask = self.transform_msk(mask).int()

        name = img_name.split('.jpg')[0]
        return {
            'image': img,
            'label': mask,
            'p_label': point_label,
            'pt': pt,
            'image_meta_dict': {'filename_or_obj': name},
        }
