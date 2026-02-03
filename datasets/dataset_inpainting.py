import os
import numpy as np
import random
import sys
import os
import torch
import glob
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image
import argparse
import cv2
import re

def sort_list_by_index(lst):
    def extract_index(file_path):
        match = re.search(r'_(\d+)_', file_path)
        if match:
            return int(match.group(1))
        else:
            return 0

    return sorted(lst, key=extract_index)

def split_train_val(image_groups, split_ratio=0.9):
    all_groups = list(image_groups.keys())
    random.shuffle(all_groups)

    split_index = int(len(all_groups) * split_ratio)
    train_groups = all_groups[:split_index]
    val_groups = all_groups[split_index:]

    train_set = {key: image_groups[key] for key in train_groups}
    val_set = {key: image_groups[key] for key in val_groups}

    return train_set, val_set


def get_image_groups(folder_path):
    image_groups = {}

    for file_name in np.sort(os.listdir(folder_path)):
        if file_name.endswith('.png'):
            parts = file_name.split('_') # img_i_*.png
            if parts[0] == 'img' and parts[-1].endswith('.png'):
                i = int(parts[1])
                key = f'img_{i}'
                if key not in image_groups:
                    image_groups[key] = []
                
                image_groups[key].append(f'{file_name}')
                        
    return image_groups


class createTrainDataset(Dataset):
    def __init__(self, base_path, img_list, transform, size):
        super(createTrainDataset,self).__init__()
        self.base_path=base_path
        self.input_transform = transform
        self.size = size
        self.img_list = img_list
        
    def safe_read(self, img_path):
        img = cv2.imread(img_path, 0)
        if img is None:
            raise FileNotFoundError(f"Image not found or unable to read: {img_path}")
        try:
            img = cv2.resize(img, (self.size, self.size))
        except cv2.error as e:
            raise RuntimeError(f"Error resizing image {img_path}: {str(e)}")
        return img
        
    def __getitem__(self,index):
        imgs = sorted(self.img_list[index])  
        # ['img_3929_1.png', 'img_3929_2.png', 'img_3929_2_unfold.png', 'img_3929_2_unfold_mask.png', 'img_3929_3.png']
   
        img_gt_forward = self.safe_read(os.path.join(self.base_path,imgs[0]))
        img_gt = self.safe_read(os.path.join(self.base_path,imgs[1]))
        img_gt_backward = self.safe_read(os.path.join(self.base_path,imgs[4]))
        
        img_mov_sff = self.safe_read(os.path.join(self.base_path,imgs[2]))
        mask_mov_sff = self.safe_read(os.path.join(self.base_path,imgs[3]))
        mask_mov_sff = (mask_mov_sff/255.0).astype(np.float32)

        if self.input_transform is not None:
            tensor_forward = self.input_transform(img_gt_forward) 
            tensor_backward = self.input_transform(img_gt_backward) 
            tensor_gt = self.input_transform(img_gt)
            tensor_mov_sff = self.input_transform(img_mov_sff)
            tensor_mask = torch.from_numpy(mask_mov_sff.astype(np.float32)).unsqueeze(0)

        data = {'forward':tensor_forward,'backward':tensor_backward,'gt':tensor_gt,
                'sff':tensor_mov_sff,'mask':tensor_mask} # mask: 暗线0, 正常区域1

        return data


    
    def __len__(self):
        return len(self.img_list)
    


class createTestDataset():
    def __init__(self, img_path, mask_path):
        super(createTestDataset, self).__init__()
        self.img_path = img_path
        self.mask_path = mask_path
        self.img_list = sorted(os.listdir(img_path))
        self.mask_list = sorted(os.listdir(mask_path))
      
    def __getitem__(self, index):
        img_name = self.img_list[index]
        img = cv2.imread(os.path.join(self.img_path, img_name), 0)
        
        mask = None
        mask_path = os.path.join(self.mask_path, img_name)
        if os.path.exists(mask_path):
            mask = cv2.imread(mask_path, 0)

        data = {'img': img, 'mask': mask}
        return data
    
    def __len__(self):
        return len(self.img_list)

             

        
def LoadData(cfg):
    input_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(0.5,0.5)
    ])
    
    image_groups = get_image_groups(cfg['data']['root_dataset'])
    train_set, val_set = split_train_val(image_groups, split_ratio=0.95)
    
    train_list = list(train_set.values())
    val_list = list(val_set.values())

    train_dataset=createTrainDataset(base_path=cfg['data']['root_dataset'], img_list=train_list, transform=input_transform, size=cfg['data']['image_size'])
    val_dataset=createTrainDataset(base_path=cfg['data']['root_dataset'],img_list=val_list,transform=input_transform,size=cfg['data']['image_size'])

    return train_dataset,val_dataset


def process_images(folder_path):
    # Get a list of all image files in the folder
    images = [f for f in os.listdir(folder_path) if f.endswith('.png')]
    error_images = []

    for image in images:
        image_path = os.path.join(folder_path, image)
        try:
            # Try to read the image
            img = cv2.imread(image_path)
            if img is None:
                raise Exception("Image read error")
        except Exception as e:
            # Print the image name if there is an error
            print(f"Error reading {image}")
            error_images.append(image)

    return error_images




