"""
paper: GridDehazeNet: Attention-Based Multi-Scale Network for Image Dehazing
file: train_data.py
about: build the training dataset
author: Xiaohong Liu
date: 01/08/19
"""

# --- Imports --- #
import os
import torch.utils.data as data
from PIL import Image
from random import randrange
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
        prefix + '.jpg',
        prefix + '.png',
    ])
    for candidate in candidates:
        if os.path.exists(os.path.join(clear_dir, candidate)):
            return candidate
    raise FileNotFoundError('Ground truth image not found for {} in {}'.format(haze_name, clear_dir))


# --- Training dataset --- #
class TrainData(data.Dataset):
    def __init__(self, crop_size, train_data_dir):
        super().__init__()
        train_list = os.path.join(train_data_dir, 'trainlist.txt')
        hazy_dir = os.path.join(train_data_dir, 'hazy')
        clear_dir = os.path.join(train_data_dir, 'clear')

        if os.path.exists(train_list):
            with open(train_list) as f:
                contents = f.readlines()
                haze_names = [i.strip() for i in contents if i.strip()]
        else:
            haze_names = sorted(os.listdir(hazy_dir))

        gt_names = [_resolve_gt_name(clear_dir, name) for name in haze_names]

        self.haze_names = haze_names
        self.gt_names = gt_names
        self.crop_size = crop_size
        self.train_data_dir = train_data_dir

    def get_images(self, index):
        crop_width, crop_height = self.crop_size
        haze_name = self.haze_names[index]
        gt_name = self.gt_names[index]

        haze_img = Image.open(os.path.join(self.train_data_dir, 'hazy', haze_name)).convert('RGB')
        gt_img = Image.open(os.path.join(self.train_data_dir, 'clear', gt_name)).convert('RGB')

        width, height = haze_img.size

        if width < crop_width or height < crop_height:
            raise Exception('Bad image size: {}'.format(gt_name))

        # --- x,y coordinate of left-top corner --- #
        x, y = randrange(0, width - crop_width + 1), randrange(0, height - crop_height + 1)
        haze_crop_img = haze_img.crop((x, y, x + crop_width, y + crop_height))
        gt_crop_img = gt_img.crop((x, y, x + crop_width, y + crop_height))

        # --- Transform to tensor --- #
        transform_haze = Compose([ToTensor(), Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        transform_gt = Compose([ToTensor()])
        haze = transform_haze(haze_crop_img)
        gt = transform_gt(gt_crop_img)

        # --- Check the channel is 3 or not --- #
        if list(haze.shape)[0] != 3 or list(gt.shape)[0] != 3:
            raise Exception('Bad image channel: {}'.format(gt_name))

        return haze, gt

    def __getitem__(self, index):
        res = self.get_images(index)
        return res

    def __len__(self):
        return len(self.haze_names)

