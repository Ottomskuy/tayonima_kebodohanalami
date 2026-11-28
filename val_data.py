"""
paper: GridDehazeNet: Attention-Based Multi-Scale Network for Image Dehazing
file: val_data.py
about: build the validation/test dataset
author: Xiaohong Liu
date: 01/08/19
"""

# --- Imports --- #
import os
import torch.utils.data as data
from PIL import Image
from torchvision.transforms import Compose, ToTensor, Normalize


def _resolve_gt_name(clear_dir, haze_name):
    """Resolve matching ground-truth filename in clear_dir for RESIDE/SOTS and NH-HAZE."""
    prefix = haze_name.split('_')[0]
    candidates = []
    if '_hazy' in haze_name:
        candidates.append(haze_name.replace('_hazy', '_GT'))
    candidates.extend([
        prefix + '_GT.png',
        prefix + '_GT.jpg',
        prefix + '.png',
        prefix + '.jpg',
    ])
    for candidate in candidates:
        if os.path.exists(os.path.join(clear_dir, candidate)):
            return candidate
    raise FileNotFoundError('Ground truth image not found for {} in {}'.format(haze_name, clear_dir))


# --- Validation/test dataset --- #
class ValData(data.Dataset):
    def __init__(self, val_data_dir):
        super().__init__()
        val_list = os.path.join(val_data_dir, 'val_list.txt')
        hazy_dir = os.path.join(val_data_dir, 'hazy')
        clear_dir = os.path.join(val_data_dir, 'clear')

        if os.path.exists(val_list):
            with open(val_list) as f:
                contents = f.readlines()
                haze_names = [i.strip() for i in contents if i.strip()]
        else:
            haze_names = sorted(os.listdir(hazy_dir))

        gt_names = [_resolve_gt_name(clear_dir, name) for name in haze_names]

        self.haze_names = haze_names
        self.gt_names = gt_names
        self.val_data_dir = val_data_dir

    def get_images(self, index):
        haze_name = self.haze_names[index]
        gt_name = self.gt_names[index]
        haze_img = Image.open(os.path.join(self.val_data_dir, 'hazy', haze_name)).convert('RGB')
        gt_img = Image.open(os.path.join(self.val_data_dir, 'clear', gt_name)).convert('RGB')

        # --- Transform to tensor --- #
        transform_haze = Compose([ToTensor(), Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        transform_gt = Compose([ToTensor()])
        haze = transform_haze(haze_img)
        gt = transform_gt(gt_img)

        return haze, gt, haze_name

    def __getitem__(self, index):
        res = self.get_images(index)
        return res

    def __len__(self):
        return len(self.haze_names)
