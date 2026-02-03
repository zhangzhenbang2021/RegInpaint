import os
import cv2
import glob
from tqdm import tqdm
from torchvision import transforms
import shutil
import numpy as np
import torch
import argparse
import importlib
from utils.tools import load_yaml,save_args_to_txt



def restore_model(model, pretrained_file):
    
    weights = torch.load(pretrained_file,map_location='cpu')['netG']
    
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


def postprocessing(warpTensor):
    # warp = ((np.array((warpTensor).cpu().data.numpy().squeeze()))*255).astype(np.uint8)
    denormalize = transforms.Normalize(-1, 2)
    warp = ((np.array(denormalize(warpTensor).cpu().data.numpy().squeeze()))*255).astype(np.uint8)
    warp = np.asarray(warp) 
    
    return warp

def split_image(image, binary_image):

    num_labels, labels = cv2.connectedComponents(binary_image)
    
    if num_labels != 3:
        return None,None,num_labels
    
    mask1 = np.zeros_like(binary_image)
    mask2 = np.zeros_like(binary_image)
    mask1[labels == 1] = 1  
    mask2[labels == 2] = 1  

    img1 = cv2.bitwise_and(image, image, mask=mask1)
    img2 = cv2.bitwise_and(image, image, mask=mask2)
    
    return img1,img2,num_labels,mask1.astype(np.float32),mask2.astype(np.float32)

def unfold_process(args,input_transform,net):
    img0 = cv2.resize(cv2.imread(os.path.join(args.input_dir,'img_0.png'),0), (args.size, args.size))
    img1 = cv2.resize(cv2.imread(os.path.join(args.input_dir,'img_1.png'),0), (args.size, args.size))
    img2 = cv2.resize(cv2.imread(os.path.join(args.input_dir,'img_2.png'),0), (args.size, args.size))
    img_1_sff = cv2.resize(cv2.imread(os.path.join(args.input_dir,'img_1_sff.png'),0), (args.size, args.size))
    img_1_mask = cv2.resize(cv2.imread(os.path.join(args.input_dir,'img_1_mask.png'),0), (args.size, args.size))
    
    img_1_sff_1,img_1_sff_2,num_labels,mask1,mask2 = split_image(img_1_sff,img_1_mask)
    
    if num_labels != 3:
        raise ValueError(f'num_labels = {num_labels}')
    
    tensor_forward = input_transform(img0).unsqueeze(0).cuda()
    tensor_backward = input_transform(img2).unsqueeze(0).cuda()
    tensor_mov_sff_1 = input_transform(img_1_sff_1).unsqueeze(0).cuda()
    tensor_mov_sff_2 = input_transform(img_1_sff_2).unsqueeze(0).cuda()
    tensor_mask1 = torch.from_numpy(mask1).unsqueeze(0).unsqueeze(0).cuda()
    tensor_mask2 = torch.from_numpy(mask2).unsqueeze(0).unsqueeze(0).cuda()
    
    with torch.no_grad():
        _,img_warp,mask_warp,_,_,_ = net(tensor_forward, tensor_backward, tensor_mov_sff_1,tensor_mov_sff_2, tensor_mask1,tensor_mask2)
        img_warp = postprocessing(img_warp) # (2,H,W)
        mask_warp = mask_warp.squeeze(1).cpu().data.numpy() # (2,H,W)
        fused_img = mask_warp[0] * img_warp[0] + mask_warp[1] * img_warp[1]
        fused_mask = mask_warp[0]+mask_warp[1]
    
        cv2.imwrite(os.path.join(args.output_dir,f'img_1_unfold.png'),fused_img)
        cv2.imwrite(os.path.join(args.output_dir,f'img_1_mask_unfold.png'),(fused_mask*255).astype(np.uint8))
        cv2.imwrite(os.path.join(args.output_dir,'img_0.png'),img0)
        cv2.imwrite(os.path.join(args.output_dir,'img_1.png'),img1)
        cv2.imwrite(os.path.join(args.output_dir,'img_2.png'),img2)
        cv2.imwrite(os.path.join(args.output_dir,'img_1_sff.png'),img_1_sff)
        cv2.imwrite(os.path.join(args.output_dir,'img_1_mask.png'),img_1_mask)
            

def inpainting_process(args,input_transform,netG):
    img0 = cv2.resize(cv2.imread(os.path.join(args.input_dir,'img_0.png'),0), (args.size, args.size))
    img2 = cv2.resize(cv2.imread(os.path.join(args.input_dir,'img_2.png'),0), (args.size, args.size))
    img_1_unfold = cv2.resize(cv2.imread(os.path.join(args.input_dir,'img_1_unfold.png'),0), (args.size, args.size))
    img_1_mask_unfold = cv2.resize(cv2.imread(os.path.join(args.input_dir,'img_1_mask_unfold.png'),0), (args.size, args.size))
    

    tensor_forward = input_transform(img0).unsqueeze(0).cuda()
    tensor_backward = input_transform(img2).unsqueeze(0).cuda()
    tensor_mov_sff = input_transform(img_1_unfold).unsqueeze(0).cuda()
    tensor_mask = torch.from_numpy((img_1_mask_unfold.astype(np.float32))/255.0).unsqueeze(0).unsqueeze(0).cuda()
    
    with torch.no_grad():
        tensor_rec = netG(tensor_forward, tensor_backward, tensor_mov_sff, tensor_mask)
        img_rec = postprocessing(tensor_rec)
        cv2.imwrite(os.path.join(args.output_dir,'img_1_rec.png'),img_rec)
    


    

def main():
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_name", type=str, default='')
    parser.add_argument("--base_input", type=str, default='')
    parser.add_argument("--base_output", type=str, default='')
    parser.add_argument("--base_unfold_model_path", type=str, default='')
    parser.add_argument("--base_inpainting_model_path", type=str, default='')
    parser.add_argument("--unfold_name", type=str, default='')
    parser.add_argument("--inpainting_name", type=str, default='')
    parser.add_argument("--cfg_path", type=str, default='')

    args = parser.parse_args()
    args.base_input = os.path.join(args.base_input, args.data_name)
    
    args.unfold_model_path = os.path.join(args.base_unfold_model_path,f'{args.unfold_name}.pth')
    args.inpainting_model_path = os.path.join(args.base_inpainting_model_path,f'{args.inpainting_name}.pth')
    args.unfold_cfg_path = os.path.join(args.cfg_path,'LLR.yaml')
    args.inpainting_cfg_path = os.path.join(args.cfg_path,'MDRIN.yaml')
    unfold_cfg = load_yaml(args.unfold_cfg_path)
    inpainting_cfg = load_yaml(args.inpainting_cfg_path)
    args.size = unfold_cfg['data']['image_size']
    
    for arg, value in vars(args).items():
        print(f"{arg}: {value}\n")
    
    os.makedirs(args.base_output,exist_ok=True)
    save_args_to_txt(args,os.path.join(args.base_output,'config.txt'))

    sub_dirs = sorted(os.listdir(args.base_input))
    unfold_model = importlib.import_module('models.'+unfold_cfg['model']['model_name'])
    inpainting_model = importlib.import_module('models.'+inpainting_cfg['model']['model_name'])
    
    unfold_model = unfold_model.Framework(unfold_cfg['model']['start_ch']).cuda()
    inpainting_model = inpainting_model.Framework(inpainting_cfg['model']['start_ch']).cuda()
    
    unfold_model = restore_model(unfold_model,args.unfold_model_path)
    inpainting_model = restore_model(inpainting_model,args.inpainting_model_path)
    unfold_model.eval()
    inpainting_model.eval()


    input_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(0.5,0.5)
    ])


    for sub_dir in sub_dirs:
        args.input_dir = os.path.join(args.base_input,sub_dir)
        args.output_dir = os.path.join(args.base_output,sub_dir)
        os.makedirs(args.output_dir, exist_ok=True)
        unfold_process(args,input_transform,unfold_model)
        
    for sub_dir in sub_dirs:
        args.input_dir = os.path.join(args.base_output,sub_dir)
        args.output_dir = os.path.join(args.base_output,sub_dir)
        inpainting_process(args,input_transform,inpainting_model)


if __name__ == "__main__":
    main()