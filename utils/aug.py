# from model import trainfunc
import numpy as np
import torch
import torch.utils
import h5py
import matplotlib.pyplot as plt
import cv2, copy
import os

def augment(x, sz, anchors, aug = True):

    new_x = torch.zeros(x.shape[0] * anchors, *x.shape[1:3], sz, sz)
    for i in range(x.shape[0]):
        new_anchors = np.random.randint(0, 3072-sz-1, (anchors, 2))
        for j, anchor in enumerate(new_anchors): 
            new_x[i * anchors + j, :, :, :, :] = x[i, :, :, 
                                              anchor[0]:anchor[0] + sz, 
                                              anchor[1]:anchor[1] + sz]

    return new_x


def aug_data(ipath,opath,sz,border_size,t_size,anchors,random_seed = None):
    
    if random_seed != None:
        np.random.seed(random_seed)

    f = h5py.File(ipath, 'r')
    output_folder1 = opath

    if not os.path.exists(output_folder1):
        os.makedirs(output_folder1)
    
    len =  f['/volumes/raw'].shape[0] - t_size + 1
    x_sequences = torch.zeros((len,1,t_size,3072,3072))
    for i in range(len):
        for t in range(t_size):
            x_sequences[i, 0, t,:,:] =  torch.from_numpy(cv2.resize(f['/volumes/raw'][i+t],(3072, 3072)))

    indices_to_remove = []
    for i in range(x_sequences.size(0)):
        for t in range(t_size):
            if torch.all(x_sequences[i, 0, t, :, :] == 0):
                indices_to_remove.append(i)
                break
            
    X_filtered = torch.cat([x_sequences[i:i+1] for i in range(x_sequences.size(0)) if i not in indices_to_remove], dim=0)
 
    aug_x = augment(X_filtered,sz=sz,anchors=anchors)# [1, 2, 3, 4, 5, 6, 162, 163, 164, 165, 166, 167]
    for i in range(aug_x.shape[0]):
        for t in range(t_size):
            img1 = cv2.copyMakeBorder(aug_x[i,0,t,:,:].numpy(), border_size, border_size, border_size, border_size, cv2.BORDER_CONSTANT, value=0)
            cv2.imwrite(os.path.join(output_folder1, f'img_{i}_{t}.png'),img1)
            

sz=1024
bsz=40
anchors=8
tsz=3
aug_data('./raw_data/sample_A_padded_20160501.hdf',f'./paper2_data/aug_data_{sz}_{tsz}/a_padded',sz,bsz,anchors=anchors,t_size=tsz,random_seed = 999)
aug_data('./raw_data/sample_B_padded_20160501.hdf',f'./paper2_data/aug_data_{sz}_{tsz}/b_padded',sz,bsz,anchors=anchors,t_size=tsz,random_seed = 999)
aug_data('./raw_data/sample_C_padded_20160501.hdf',f'./paper2_data/aug_data_{sz}_{tsz}/c_padded',sz,bsz,anchors=anchors,t_size=tsz,random_seed = 999)

  
    