"""
Split NH-HAZE dataset (55 pairs: 01-55) into:
- Training set: 01-45 (45 pairs) -> ./data/train/nh_haze/{hazy, clear} + trainlist.txt
- Testing set : 46-55 (10 pairs) -> ./data/test/nh_haze/{hazy, clear} + val_list.txt
"""

import os
import shutil


SOURCE_DIR = './NH-HAZE'
TRAIN_DIR = './data/train/nh_haze'
TEST_DIR = './data/test/nh_haze'

TRAIN_RANGE = range(1, 46)   # 01 - 45 (45 pairs)
TEST_RANGE = range(46, 56)   # 46 - 55 (10 pairs)


def copy_split(indices, target_dir, list_filename):
    hazy_dst = os.path.join(target_dir, 'hazy')
    clear_dst = os.path.join(target_dir, 'clear')
    os.makedirs(hazy_dst, exist_ok=True)
    os.makedirs(clear_dst, exist_ok=True)

    haze_filenames = []
    missing = []

    for idx in indices:
        prefix = f'{idx:02d}'
        hazy_name = f'{prefix}_hazy.png'
        gt_name = f'{prefix}_GT.png'

        hazy_src = os.path.join(SOURCE_DIR, hazy_name)
        gt_src = os.path.join(SOURCE_DIR, gt_name)

        if not os.path.exists(hazy_src) or not os.path.exists(gt_src):
            missing.append(prefix)
            continue

        shutil.copy2(hazy_src, os.path.join(hazy_dst, hazy_name))
        shutil.copy2(gt_src, os.path.join(clear_dst, gt_name))
        haze_filenames.append(hazy_name)

    list_path = os.path.join(target_dir, list_filename)
    with open(list_path, 'w', encoding='utf-8') as f:
        for name in haze_filenames:
            f.write(name + '\n')

    return len(haze_filenames), missing, list_path


def main():
    if not os.path.isdir(SOURCE_DIR):
        raise FileNotFoundError(f'Source folder tidak ditemukan: {SOURCE_DIR}')

    train_count, train_missing, train_list = copy_split(TRAIN_RANGE, TRAIN_DIR, 'trainlist.txt')
    test_count, test_missing, test_list = copy_split(TEST_RANGE, TEST_DIR, 'val_list.txt')

    print(f'Training split selesai: {train_count} pasang -> {TRAIN_DIR} (list: {train_list})')
    if train_missing:
        print(f'  [Peringatan] Pasangan training tidak ditemukan: {train_missing}')

    print(f'Testing split selesai : {test_count} pasang -> {TEST_DIR} (list: {test_list})')
    if test_missing:
        print(f'  [Peringatan] Pasangan testing tidak ditemukan: {test_missing}')


if __name__ == '__main__':
    main()
