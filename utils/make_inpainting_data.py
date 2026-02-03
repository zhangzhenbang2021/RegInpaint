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
from models.unfold import Framework
import cv2
import re


def load_checkpoint(model_path):
    weights = torch.load(model_path,map_location='cpu')
    epoch = None
    if 'epoch' in weights:
        epoch = weights.pop('epoch')
    if 'state_dict' in weights:
        state_dict = (weights['state_dict'])
    else:
        state_dict = weights
    return epoch, state_dict

def restore_model(model, pretrained_file):
    epoch, weights = load_checkpoint(pretrained_file)

    model_keys = set(model.state_dict().keys())
    weight_keys = set(weights.keys())

    # load weights by name
    weights_not_in_model = sorted(list(weight_keys - model_keys))
    model_not_in_weights = sorted(list(model_keys - weight_keys))
    if len(model_not_in_weights):
        print('Warning: There are weights in model but not in pre-trained.')
        for key in (model_not_in_weights):
            print(key)
            weights[key] = model.state_dict()[key]
    if len(weights_not_in_model):
        print('Warning: There are pre-trained weights not in model.')
        for key in (weights_not_in_model):
            print(key)
        from collections import OrderedDict
        new_weights = OrderedDict()
        for key in model_keys:
            new_weights[key] = weights[key]
        weights = new_weights

    model.load_state_dict(weights)
    return model


def sort_list_by_index(lst):
    def extract_index(file_path):
        match = re.search(r'_(\d+)_', file_path)
        if match:
            return int(match.group(1))
        else:
            return 0

    return sorted(lst, key=extract_index)


def get_image_groups(folder_path):
    image_groups = {}

    for subfolder in sorted(os.listdir(folder_path)):
        subfolder_path = os.path.join(folder_path, subfolder)
        if os.path.isdir(subfolder_path) and subfolder_path.endswith('warp'):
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
        img_gt = self.safe_read(os.path.join(self.base_path,imgs[1]))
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
            tensor_gt = self.input_transform(img_gt) 
            tensor_mov_sff_1 = self.input_transform(img_mov_sff_1)
            tensor_mov_sff_2 = self.input_transform(img_mov_sff_2)
            tensor_mask1 = torch.from_numpy(mask1).unsqueeze(0)
            tensor_mask2 = torch.from_numpy(mask2).unsqueeze(0)

        data = {'forward':tensor_forward,'backward':tensor_backward,
                'sff_1':tensor_mov_sff_1,'sff_2':tensor_mov_sff_2,
                'mask1':tensor_mask1,'mask2':tensor_mask2,
                'gt':tensor_gt}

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

             

        
def LoadData(args):
    input_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(0.5,0.5)
    ])
    
    image_groups = get_image_groups(args.root_dataset)
    all_groups = list(image_groups.keys())
    train_set = {key: image_groups[key] for key in all_groups}

    train_list = list(train_set.values())
    train_dataset=createTrainDataset(base_path=args.root_dataset, img_list=train_list, transform=input_transform, size=args.size)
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
    
    
def postprocessing(warpTensor):
    denormalize = transforms.Normalize(-1, 2)
    warp = ((np.array(denormalize(warpTensor).cpu().data.numpy().squeeze()))*255).astype(np.uint8)
    warp = np.asarray(warp) 
    
    return warp


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, default=1024+80)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--root_dataset", type=str, default='')
    parser.add_argument("--output_dir", type=str, default='')
    parser.add_argument("--model_path", type=str, default='')


    args = parser.parse_args()
    os.makedirs(args.output_dir,exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    aligner = Framework(args).to(device)
    aligner = restore_model(aligner,args.model_path)
    aligner.eval()
    
    model_device = next(aligner.parameters()).device 

    train_loader=LoadData(args)
    for i_batch, data_blob in enumerate(train_loader):
        
        image1,image3,image2_sff_1,image2_sff_2,mask1,mask2,img_gt = data_blob['forward'].to(model_device),data_blob['backward'].to(model_device),data_blob['sff_1'].to(model_device),data_blob['sff_2'].to(model_device),data_blob['mask1'].to(model_device),data_blob['mask2'].to(model_device),data_blob['gt'].to(model_device)

        with torch.no_grad():
            f_xy,img_warp,mask_warp = aligner(image1,image3,
                                            image2_sff_1,image2_sff_2,
                                            mask1,mask2) # (B,1,H,W) --> (2B,2,H,W),(2B,1,H,W),(2B,1,H,W)
            img_warp = postprocessing(img_warp) # (2,H,W)
            image1 = postprocessing(image1)
            image3 = postprocessing(image3)
            img_gt = postprocessing(img_gt)
            
            mask_warp = mask_warp.squeeze(1).cpu().data.numpy() # (2,H,W)
            fused_img = mask_warp[0] * img_warp[0] + mask_warp[1] * img_warp[1]
            fused_mask = mask_warp[0]+mask_warp[1]
            cv2.imwrite(os.path.join(args.output_dir,f'img_{i_batch:04d}_2_unfold.png'),fused_img)
            cv2.imwrite(os.path.join(args.output_dir,f'img_{i_batch:04d}_2_unfold_mask.png'),(fused_mask*255).astype(np.uint8))
            
            cv2.imwrite(os.path.join(args.output_dir,f'img_{i_batch:04d}_1.png'),image1)
            cv2.imwrite(os.path.join(args.output_dir,f'img_{i_batch:04d}_2.png'),img_gt)
            cv2.imwrite(os.path.join(args.output_dir,f'img_{i_batch:04d}_3.png'),image3)

            
    print('over')

