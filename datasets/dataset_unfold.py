import os
import numpy as np
import random
import sys
import os
import torch
import glob
from torchvision import transforms
from torch.utils.data import Dataset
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

    for subfolder in sorted(os.listdir(folder_path)):
        subfolder_path = os.path.join(folder_path, subfolder)
        # if os.path.isdir(subfolder_path) and subfolder_path.endswith('warp'):
        if os.path.isdir(subfolder_path):
            print(subfolder_path)
            for file_name in np.sort(os.listdir(subfolder_path)):
                if file_name.endswith('.png'):
                    parts = file_name.split('_') # img_i_*.png
                    if parts[0] == 'img' and parts[-1].endswith('.png'):
                        i = int(parts[1])
                        key = f'{subfolder}/img_{i}'
                        if key not in image_groups:
                            image_groups[key] = []
                        
                        image_groups[key].append(f'{subfolder}/{file_name}')
                        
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
        imgs = sorted(self.img_list[index]) # subfolder/img_index_*.png
        # ['a_padded_warp/img_1294_1.png', 'a_padded_warp/img_1294_2.png', 
        # 'a_padded_warp/img_1294_2_mask1.png', 'a_padded_warp/img_1294_2_mask2.png', 
        # 'a_padded_warp/img_1294_2_sff.png', 'a_padded_warp/img_1294_2_sff_1.png', 
        # 'a_padded_warp/img_1294_2_sff_2.png', 'a_padded_warp/img_1294_3.png']
        
        img_gt_forward = self.safe_read(os.path.join(self.base_path,imgs[0]))
        img_gt_backward = self.safe_read(os.path.join(self.base_path,imgs[-1]))
        img_mov_sff_1 = self.safe_read(os.path.join(self.base_path,imgs[-3]))
        img_mov_sff_2 = self.safe_read(os.path.join(self.base_path,imgs[-2]))
        mask1 = self.safe_read(os.path.join(self.base_path,imgs[2]))
        mask2 = self.safe_read(os.path.join(self.base_path,imgs[3]))
        mask1 = (mask1/255.0).astype(np.float32)
        mask2 = (mask2/255.0).astype(np.float32)

        if self.input_transform is not None:
            tensor_forward = self.input_transform(img_gt_forward) 
            tensor_backward = self.input_transform(img_gt_backward) 
            tensor_mov_sff_1 = self.input_transform(img_mov_sff_1)
            tensor_mov_sff_2 = self.input_transform(img_mov_sff_2)
            tensor_mask1 = torch.from_numpy(mask1).unsqueeze(0)
            tensor_mask2 = torch.from_numpy(mask2).unsqueeze(0)

        data = {'forward':tensor_forward,'backward':tensor_backward,
                'sff_1':tensor_mov_sff_1,'sff_2':tensor_mov_sff_2,
                'mask1':tensor_mask1,'mask2':tensor_mask2}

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
    # print(train_list[:10])
    # print(val_list[:1000])
    train_dataset=createTrainDataset(base_path=cfg['data']['root_dataset'], 
                                     img_list=train_list, transform=input_transform, 
                                     size=cfg['data']['image_size']) 
    val_dataset=createTrainDataset(base_path=cfg['data']['root_dataset'],
                                   img_list=val_list, transform=input_transform, 
                                   size=cfg['data']['image_size'])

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


def save_tmp(forward_fixed,out_path):
    denormalize = transforms.Normalize(-1, 2)  
    forward_fixed = forward_fixed[0]
    fix = ((np.array(denormalize(forward_fixed).data.numpy().squeeze()))*255).astype(np.uint8)
    fix = np.asarray(fix)
    cv2.imwrite(out_path, fix)
    

# if __name__ == '__main__':
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--size', type=int, default=1024+80)
#     parser.add_argument('--batch', type=int, default=1)
#     parser.add_argument("--root_dataset", type=str, default='/home/zhangzhenbang/storage/mult_work/paper2/corr/data/paper3_data/aug_data_1024_3_sff')
#     parser.add_argument("--workers", type=int, default=1)
#     args = parser.parse_args()

#     train_loader,valid_loader=LoadData(args)
#     for i_batch, data_blob in enumerate(train_loader):
        
#         image1,image3,image2_sff_1,image2_sff_2,mask1,mask2 = data_blob['forward'],data_blob['backward'],data_blob['sff_1'],data_blob['sff_2'],data_blob['mask1'],data_blob['mask2']
#         print(image1.size(),image3.size(),image2_sff_1.size(),image2_sff_2.size(),mask1.size(),mask2.size())
#         unique_elements1 = torch.unique(mask1)
#         unique_elements2 = torch.unique(mask2)
#         print(unique_elements1,unique_elements2)
#         break
        
#     print('over')


    # img_path = '/home/zhangzb/code/paper2/data/paper3_data/test/serial_A+_img_warp_1.0_sff'
    # mask_path = '/home/zhangzb/code/paper2/data/paper3_data/test/serial_A+_mask_warp_1.0_sff'
    # dataset = createTestDataset(img_path, mask_path)
    
    # for index in range(len(dataset)):
    #     data = dataset[index]
    #     img = data['img']  # 图像
    #     mask = data['mask']  # 掩码，可能为 None

    #     # 处理图像和掩码
    #     print(f"Image {index + 1} shape:", img.shape)
    #     if mask is not None:
    #         print(f"Mask {index + 1} shape:", mask.shape)
    #     else:
    #         print(f"No mask for image {index + 1}")
