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
from flow_synthesis import gen_flow,gen_line,image_warp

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
        if os.path.isdir(subfolder_path) and subfolder_path.endswith('warp'):
            print(subfolder_path)
            for file_name in np.sort(os.listdir(subfolder_path)):
                if file_name.endswith('.png'):
                    parts = file_name.split('_') # img_i_j.png
                    if parts[0] == 'img' and parts[-1].endswith('.png'):
                        i = int(parts[1])
                        key = f'{subfolder}/img_{i}'
                        if key not in image_groups:
                            image_groups[key] = []
                        
                        image_groups[key].append(f'{subfolder}/{file_name}')
                        
    return image_groups


class createDataset(Dataset):
    def __init__(self, base_path, img_list, transform, size):
        super(createDataset,self).__init__()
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
    
    def degradation(self, img):
        flag = False
        while flag == False:
            height = self.size
            width = self.size
            line_width = random.randint(5, 50)
            fold_width = random.randint(line_width+1, 80)


            k1 = random.randint(1, 4)

            if k1 == 1:
                k2 = 3 
            elif k1 == 2:
                k2 = 4  
            elif k1 == 3:
                k2 = 1  
            else:
                k2 = 2
                
            if k1 == 1:
                x = random.randint(width // 2 - width // 8, width // 2 + width // 8)
                p1 = [0, x]
            elif k1 == 2:
                x = random.randint(height // 2 - height // 8, height // 2 + height // 8)
                p1 = [x, width]
            elif k1 == 3:
                x = random.randint(width // 2 - width // 8, width // 2 + width // 8)
                p1 = [height, x]
            else:
                x = random.randint(height // 2 - height // 8, height // 2 + height // 8)
                p1 = [x, 0]
            
            if k2 == 1:
                x = random.randint(width // 2 - width // 8, width // 2 + width // 8)
                p2 = [0, x]
            elif k2 == 2:
                x = random.randint(height // 2 - height // 8, height // 2 + height // 8)
                p2 = [x, width]
            elif k2 == 3:
                x = random.randint(width // 2 - width // 8, width // 2 + width // 8)
                p2 = [height, x]
            else:
                x = random.randint(height // 2 - height // 8, height // 2 + height // 8)
                p2 = [x, 0]
            
            dis_k = random.uniform(0.00001, 0.1)
            k, b = gen_line(p1, p2)
            flow, flow2, mask = gen_flow(height, width, k, b, line_width, fold_width, dis_k)

            deformed = image_warp(img, flow, mode='bilinear')  # nearest or bilinear

            deformed = (deformed * mask).astype(np.uint8)
            # deformed = deformed[self.offset:-self.offset, self.offset:-self.offset]
            # flow = flow[self.offset:-self.offset, self.offset:-self.offset]
            # flow2 = flow2[self.offset:-self.offset, self.offset:-self.offset]
            # # mask = mask[self.offset:-self.offset, self.offset:-self.offset]

            pos = np.where(deformed == 0)
            count = len(pos[0])
            if count < 100:
                flag = False
            else:
                flag = True
        # deformed = deformed + (1 - mask) * random.randint(0, 60)
        # deformed = (deformed).astype(np.uint8)

        return deformed, flow2, mask
    
    def split_image(self, image, binary_image):
        binary_image = (binary_image*255).astype(np.uint8)
        num_labels, labels = cv2.connectedComponents(binary_image)
        
        if num_labels != 3:
            return None,None,num_labels
        
        mask1 = np.zeros_like(binary_image)
        mask2 = np.zeros_like(binary_image)
        mask1[labels == 1] = 1  
        mask2[labels == 2] = 1  

        img1 = cv2.bitwise_and(image, image, mask=mask1)
        img2 = cv2.bitwise_and(image, image, mask=mask2)
        
        return img1,img2,num_labels,mask1,mask2





	

        
    def __getitem__(self,index):
        imgs = sorted(self.img_list[index]) # subfolder/img_index_*.png
        # print(imgs)
        img_mov = self.safe_read(os.path.join(self.base_path,imgs[1]))
        img_mov_sff,_,mask = self.degradation(img_mov)
        img_gt_forward = self.safe_read(os.path.join(self.base_path,imgs[0]))
        img_gt_backward = self.safe_read(os.path.join(self.base_path,imgs[2]))
        img_mov_sff_1,img_mov_sff_2,num_labels,mask1,mask2 = self.split_image(img_mov_sff,mask)
        
        if num_labels!=3:
            raise ValueError(f"{os.path.join(self.base_path,imgs[1])}, num_labels={num_labels}, error split!")

        if self.input_transform is not None:
            tensor_forward = self.input_transform(img_gt_forward) 
            tensor_backward = self.input_transform(img_gt_backward) 
            tensor_moving = self.input_transform(img_mov)
            tensor_mov_sff = self.input_transform(img_mov_sff)
            tensor_mov_sff_1 = self.input_transform(img_mov_sff_1)
            tensor_mov_sff_2 = self.input_transform(img_mov_sff_2)
            tensor_mask1 = torch.from_numpy(mask1).unsqueeze(0)
            tensor_mask2 = torch.from_numpy(mask2).unsqueeze(0)

        data = {'forward':tensor_forward,'moving':tensor_moving,
                'backward':tensor_backward,'sff':tensor_mov_sff,
                'sff_1':tensor_mov_sff_1,'sff_2':tensor_mov_sff_2,
                'base_path':self.base_path,'img_names':imgs,
                'mask1':tensor_mask1,'mask2':tensor_mask2}

        return data


    
    def __len__(self):
        return len(self.img_list)
    


        

        
def LoadData(args):
    input_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(0.5,0.5)
    ])
    
    image_groups = get_image_groups(args.root_dataset)
    all_groups = list(image_groups.keys())
    train_set = {key: image_groups[key] for key in all_groups}
    train_list = list(train_set.values())
    
    train_dataset=createDataset(base_path=args.root_dataset, img_list=train_list, transform=input_transform, size=args.size)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch,
        num_workers=args.workers, pin_memory=True, shuffle=True)
    
    return train_loader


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
    
    
def degradation(img,size):
    flag = False
    while flag == False:
        height = size
        width = size
        line_width = random.randint(5, 50)
        fold_width = random.randint(line_width+1, 80)


        k1 = random.randint(1, 4)

        if k1 == 1:
            k2 = 3 
        elif k1 == 2:
            k2 = 4  
        elif k1 == 3:
            k2 = 1  
        else:
            k2 = 2 
            
        if k1 == 1:
            x = random.randint(width // 2 - width // 8, width // 2 + width // 8)
            p1 = [0, x]
        elif k1 == 2:
            x = random.randint(height // 2 - height // 8, height // 2 + height // 8)
            p1 = [x, width]
        elif k1 == 3:
            x = random.randint(width // 2 - width // 8, width // 2 + width // 8)
            p1 = [height, x]
        else:
            x = random.randint(height // 2 - height // 8, height // 2 + height // 8)
            p1 = [x, 0]
        
        if k2 == 1:
            x = random.randint(width // 2 - width // 8, width // 2 + width // 8)
            p2 = [0, x]
        elif k2 == 2:
            x = random.randint(height // 2 - height // 8, height // 2 + height // 8)
            p2 = [x, width]
        elif k2 == 3:
            x = random.randint(width // 2 - width // 8, width // 2 + width // 8)
            p2 = [height, x]
        else:
            x = random.randint(height // 2 - height // 8, height // 2 + height // 8)
            p2 = [x, 0]
        
        dis_k = random.uniform(0.00001, 0.1)
        k, b = gen_line(p1, p2)
        flow, flow2, mask = gen_flow(height, width, k, b, line_width, fold_width, dis_k)

        deformed = image_warp(img, flow, mode='bilinear')  # nearest or bilinear

        deformed = (deformed * mask).astype(np.uint8)
        # deformed = deformed[self.offset:-self.offset, self.offset:-self.offset]
        # flow = flow[self.offset:-self.offset, self.offset:-self.offset]
        # flow2 = flow2[self.offset:-self.offset, self.offset:-self.offset]
        # # mask = mask[self.offset:-self.offset, self.offset:-self.offset]

        pos = np.where(deformed == 0)
        count = len(pos[0])
        if count < 100:
            flag = False
        else:
            flag = True
    # deformed = deformed + (1 - mask) * random.randint(0, 60)
    # deformed = (deformed).astype(np.uint8)

    return deformed, flow2, mask


from scipy.ndimage import gaussian_filter
from scipy.ndimage import map_coordinates
import matplotlib.pyplot as plt  
import os
import re

def get_ij_from_filename(filename):
    match = re.match(r'img_(\d+)_(\d+).png', filename)
    if match:
        i_value = int(match.group(1))
        j_value = int(match.group(2))
        return i_value, j_value
    else:
        return None, None

def elastic_transform(image, alpha, sigma, random_state=None):

    if random_state is None:
        random_state = np.random.RandomState(None)

    shape = image.shape
    dx = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma) * alpha
    dy = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma) * alpha
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))
    imageC = map_coordinates(image, indices, order=1, mode='constant').reshape(shape)
    return imageC

def make_test_serial(inpath, outpath, outmaskpath, k=1, alpha=1.0, sigma=0.08):

    img_names = sorted(os.listdir(inpath))
    count = 0

    if not os.path.exists(outpath):
        os.makedirs(outpath)
    if not os.path.exists(outmaskpath):
        os.makedirs(outmaskpath)

    for name in img_names:
        img_path = os.path.join(inpath, name)
        if not name.endswith('.png'):  
            continue
        
        img = cv2.imread(img_path, 0)

        if count == k:
            img = elastic_transform(img, alpha=img.shape[1]*alpha,
                                            sigma=img.shape[1] * sigma)
            img, _, mask = degradation(img,size=img.shape[0]) 
            mask = (mask * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(outpath, name), img)
            cv2.imwrite(os.path.join(outmaskpath, name), mask)
            count = 0
        else:
            cv2.imwrite(os.path.join(outpath, name), img)
            count += 1

def make_train_data():
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, default=1024+80)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument("--root_dataset", type=str, default='')
    parser.add_argument("--out_path", type=str, default='')
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    train_loader=LoadData(args)
    for i_batch, data_blob in enumerate(train_loader):
        
        image1,image2,image3,image2_sff,image2_sff_1,image2_sff_2,base_path,img_names,mask1,mask2 = data_blob['forward'],data_blob['moving'],data_blob['backward'],data_blob['sff'],data_blob['sff_1'],data_blob['sff_2'],data_blob['base_path'],data_blob['img_names'],data_blob['mask1'],data_blob['mask2']
        # print(image1.size(),image2.size(),image3.size(),image2_sff.size(),image2_sff_1.size(),image2_sff_2.size(),mask1.size(),mask2.size())
        match = re.match(r'(.+)/img_(\d+)_.*\.png', img_names[0][0])
        if match:
            subfolder = match.group(1)  
            index = match.group(2)  
            img_path = os.path.join(args.out_path,subfolder)
            os.makedirs(img_path,exist_ok=True)
            save_tmp(image1,os.path.join(img_path,f'img_{index}_1.png'))
            save_tmp(image2,os.path.join(img_path,f'img_{index}_2.png'))
            save_tmp(image3,os.path.join(img_path,f'img_{index}_3.png'))
            save_tmp(image2_sff,os.path.join(img_path,f'img_{index}_2_sff.png'))

            mask1 = ((np.array(mask1.data.numpy().squeeze()))*255).astype(np.uint8)
            cv2.imwrite(os.path.join(img_path,f'img_{index}_2_mask1.png'),mask1)
            mask2 = ((np.array(mask2.data.numpy().squeeze()))*255).astype(np.uint8)
            cv2.imwrite(os.path.join(img_path,f'img_{index}_2_mask2.png'),mask2)

            save_tmp(image2_sff_1,os.path.join(img_path,f'img_{index}_2_sff_1.png'))
            save_tmp(image2_sff_2,os.path.join(img_path,f'img_{index}_2_sff_2.png'))
                
        else:
            print("No match found.")
            
    print('over')
    
    

if __name__ == '__main__':
    
    make_train_data()

