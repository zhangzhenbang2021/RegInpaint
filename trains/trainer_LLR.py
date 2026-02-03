import os
import time
import glob
import math
import importlib
from datetime import datetime
import numpy as np
from torchvision import transforms
import cv2
from functools import partial
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from utils.tools import set_seed,set_device,dense_flow
from utils.loss import unfold_loss
from datasets.dataset_unfold import LoadData

class Trainer():

    def __init__(self, cfg):
        self.cfg = cfg

        self.epoch = 0
        self.iteration = 0
        
        self.train_dataset,self.vaild_dataset = LoadData(cfg)
        worker_init_fn = partial(set_seed, base=cfg['training']['seed'])
        self.train_sampler = None
        self.vaild_sampler = None
        if self.cfg['training']['distributed']:
            self.train_sampler = DistributedSampler(self.train_dataset, shuffle=True, 
                                                    num_replicas=self.cfg['training']['world_size'], 
                                                    rank=self.cfg['training']['local_rank'])
            self.vaild_sampler = DistributedSampler(self.vaild_dataset, shuffle=False, 
                                                    num_replicas=self.cfg['training']['world_size'], 
                                                    rank=self.cfg['training']['local_rank'])
            
            
        self.train_loader = DataLoader(self.train_dataset, 
            batch_size= self.cfg['training']['batch_size'] // self.cfg['training']['world_size'],
            shuffle=(self.train_sampler is None), num_workers=self.cfg['training']['num_workers'],
            pin_memory=True, sampler=self.train_sampler, worker_init_fn=worker_init_fn)
        self.vaild_loader = DataLoader(self.vaild_dataset, 
            batch_size= self.cfg['training']['batch_size'] // self.cfg['training']['world_size'],
            shuffle=(self.vaild_sampler is None), num_workers=self.cfg['training']['num_workers'],
            pin_memory=True, sampler=self.vaild_sampler, worker_init_fn=worker_init_fn)
        self.batch_size= self.cfg['training']['batch_size'] // self.cfg['training']['world_size']
        print('self.batch_size is',self.batch_size)
        
        
        # set up losses and metrics
        net = importlib.import_module('models.'+cfg['model']['model_name'])
        self.netG = set_device(net.Framework(cfg['model']['start_ch']))
        
        self.optimG = torch.optim.Adam(self.netG.parameters(), lr=float(self.cfg['training']['lr']), 
                                       betas=(self.cfg['training']['beta1'], self.cfg['training']['beta2']))

        self.load()
        
        if self.cfg['training']['distributed']:
            self.netG = DDP(self.netG, device_ids=[self.cfg['training']['local_rank']], output_device=self.cfg['training']['local_rank'], 
                            broadcast_buffers=True, find_unused_parameters=True)
                        

    # process input and calculate loss every training epoch
    def _train_epoch(self):
        
        if self.cfg['training']['distributed']:
                self.train_sampler.set_epoch(self.epoch)
                
        self.adjust_learning_rate()
        record_reg_loss = 0
        record_sim_loss = 0

        for i_batch, data_blob in enumerate(self.train_loader):
            self.iteration += 1 
            self.netG.train()

            image1 = data_blob['forward']   
            image3 = data_blob['backward']
            image2_sff_1 = data_blob['sff_1']
            image2_sff_2 = data_blob['sff_2']
            mask1 = data_blob['mask1']   
            mask2 = data_blob['mask2']
            
            image1,image3,image2_sff_1,image2_sff_2,mask1,mask2 = set_device([image1,image3,image2_sff_1,image2_sff_2,mask1,mask2])

            f_xy,img_warp,mask_warp, flow_list,img_list,mask_list = self.netG(image1, image3, 
                                                                                image2_sff_1,image2_sff_2, 
                                                                                mask1,mask2)

            sim_loss, reg_loss = unfold_loss(f_xy,image1,image3,img_warp,mask_warp,
                                             flow_list,img_list,mask_list,
                                             theta=self.cfg['training']['theta'])
            total_loss = sim_loss + reg_loss
            
            self.optimG.zero_grad()
            total_loss.backward()
            self.optimG.step()      

            record_sim_loss += sim_loss
            record_reg_loss += reg_loss

            #save_image
            if self.cfg['training']['local_rank'] == 0 and i_batch % self.cfg['training']['img_save_freq'] == 0:
                inpaint_save_path = os.path.join(self.cfg['training']['save_dir'],'train_img_save_dir')
                os.makedirs(inpaint_save_path,exist_ok=True)
                self.save_img(image1.cpu(),image3.cpu(),image2_sff_1.cpu(),
                               img_warp[0:1].cpu(),f_xy[0:1].cpu(),
                               inpaint_save_path,self.epoch,i_batch)
 
        self.save(self.epoch)

        if self.cfg['training']['local_rank'] == 0:
            log_txt_path = os.path.join(self.cfg['training']['save_dir'], 'train_loss.txt')
            with open(log_txt_path, 'a') as f:
                f.write(f"Epoch: {self.epoch}, lr: {self.optimG.param_groups[0]['lr']}, "
                        f"Sim Loss: {record_sim_loss.item() * self.cfg['training']['batch_size'] / len(self.train_dataset):.4f}, "
                        f"Reg Loss: {record_reg_loss.item() * self.cfg['training']['batch_size'] / len(self.train_dataset):.4f}\n")
            
    def _valid_epoch(self):
        if self.cfg['training']['distributed']:
            self.vaild_sampler.set_epoch(self.epoch)
                
        record_reg_loss = 0
        record_sim_loss = 0
        
        self.netG.eval()

        with torch.no_grad(): 
            for i_batch, data_blob in enumerate(self.vaild_loader):
                self.iteration += 1

                image1 = data_blob['forward']   
                image3 = data_blob['backward']
                image2_sff_1 = data_blob['sff_1']
                image2_sff_2 = data_blob['sff_2']
                mask1 = data_blob['mask1']   
                mask2 = data_blob['mask2']
                
                image1,image3,image2_sff_1,image2_sff_2,mask1,mask2 = set_device([image1,image3,image2_sff_1,image2_sff_2,mask1,mask2])

                f_xy,img_warp,mask_warp, flow_list,img_list,mask_list = self.netG(image1, image3, 
                                                                                image2_sff_1,image2_sff_2, 
                                                                                mask1,mask2)

                sim_loss, reg_loss = unfold_loss(f_xy,image1,image3,img_warp,mask_warp,
                                                flow_list,img_list,mask_list,
                                                theta=self.cfg['training']['theta'])
                
                record_sim_loss += sim_loss
                record_reg_loss += reg_loss
                
                if self.cfg['training']['local_rank'] == 0 and i_batch % (self.cfg['training']['img_save_freq']//10) == 0:
                    inpaint_save_path = os.path.join(self.cfg['training']['save_dir'], 'vaild_img_save_dir')
                    os.makedirs(inpaint_save_path, exist_ok=True)
                    self.save_img(image1.cpu(),image3.cpu(),image2_sff_1.cpu(),
                                img_warp[0:1].cpu(),f_xy[0:1].cpu(),
                                inpaint_save_path,self.epoch,i_batch)

        if self.cfg['training']['local_rank'] == 0:
            log_txt_path = os.path.join(self.cfg['training']['save_dir'], 'vaild_loss.txt')
            with open(log_txt_path, 'a') as f:
                f.write(f"Epoch: {self.epoch}, lr: {self.optimG.param_groups[0]['lr']}, "
                        f"Sim Loss: {record_sim_loss.item() * self.cfg['training']['batch_size'] / len(self.vaild_dataset):.4f}, "
                        f"Reg Loss: {record_reg_loss.item() * self.cfg['training']['batch_size'] / len(self.vaild_dataset):.4f}\n")
                
    # get current learning rate
    def get_lr(self):
        return self.optimG.param_groups[0]['lr']


    def adjust_learning_rate(self):

        start_decay_epoch = self.cfg['training']['start_decay_epoch']  
        if self.epoch < start_decay_epoch:
            return  

        T = self.cfg['training']['epoch']  
        t = self.epoch  
        lr_min = 5e-6
        lr_decay = 0.5 * (1 + math.cos(math.pi * (t - start_decay_epoch) / (T - start_decay_epoch))) * (float(self.cfg['training']['lr']) - lr_min) + lr_min

        current_lr = self.get_lr()
        if lr_decay != current_lr:
            for param_group in self.optimG.param_groups:
                param_group['lr'] = lr_decay

                
    def save_img(self,forward_fixed,backward_fixed,val_mov,warpImg,flow,tmp_path,epoch,step):

        denormalize = transforms.Normalize(-1, 2)  
        # def denormalize(image_tensor):
        #     return image_tensor

        mov = ((np.array(denormalize(val_mov[0]).data.numpy().squeeze()))*255).astype(np.uint8)
        mov = np.asarray(mov)  
        cv2.imwrite(os.path.join(tmp_path, 'img_'+str(epoch)+'_'+str(step)+'_'+'mov_.png'), mov)

        forward_fixed = forward_fixed[0]
        fix = ((np.array(denormalize(forward_fixed).data.numpy().squeeze()))*255).astype(np.uint8)
        fix = np.asarray(fix)
        cv2.imwrite(os.path.join(tmp_path, 'img_'+str(epoch)+'_'+str(step)+'_forward.png'), fix)

        backward_fixed = backward_fixed[0]
        fix = ((np.array(denormalize(backward_fixed).data.numpy().squeeze()))*255).astype(np.uint8)
        fix = np.asarray(fix)  
        cv2.imwrite(os.path.join(tmp_path, 'img_'+str(epoch)+'_'+str(step)+'_backword.png'), fix)
            
        warpImg = warpImg[0]
        warp = ((np.array(denormalize(warpImg).data.numpy().squeeze()))*255).astype(np.uint8)
        warp = np.asarray(warp)  
        cv2.imwrite(os.path.join(tmp_path, 'img_'+str(epoch)+'_'+str(step)+'_'+f'warp.png'), warp)
        
        dense_flow(flow[0],save_path = os.path.join(tmp_path, 'img_'+str(epoch)+'_'+str(step)+'_'+f'flow.png'))



    # load net
    def load(self):
        if self.cfg['training']['pre_modelG'] != None:
            if self.cfg['training']['local_rank'] == 0:
                print('Loading model from {}...'.format(self.cfg['training']['pre_modelG']))
            data = torch.load(self.cfg['training']['pre_modelG'], map_location = lambda storage, loc: set_device(storage)) 
            self.netG.load_state_dict(data['netG'])
            data = torch.load(self.cfg['training']['pre_modelO'], map_location = lambda storage, loc: set_device(storage))
            self.optimG.load_state_dict(data['optimG'])
            # self.epoch = data['epoch']

        else:
            model_path = os.path.join(self.cfg['training']['save_dir'],'checkpoints')
            ckpts = [os.path.basename(i).split('.pth')[0] for i in glob.glob(os.path.join(model_path, '*.pth'))]
            ckpts.sort()
            latest_epoch = ckpts[-2] if len(ckpts)>1 else None
            
            if latest_epoch is not None:
                gen_path = os.path.join(model_path, 'gen_{}.pth'.format(str(latest_epoch).zfill(5)))
                opt_path = os.path.join(model_path, 'opt_{}.pth'.format(str(latest_epoch).zfill(5)))
                if self.cfg['training']['local_rank'] == 0:
                    print('Loading model from {}...'.format(gen_path))
                data = torch.load(gen_path, map_location = lambda storage, loc: set_device(storage)) 
                self.netG.load_state_dict(data['netG'])
                data = torch.load(opt_path, map_location = lambda storage, loc: set_device(storage))
                self.optimG.load_state_dict(data['optimG'])
                self.epoch = data['epoch']
            else:
                if self.cfg['training']['local_rank'] == 0:
                    print('Warnning: There is no trained model found. An initialized model will be used.')

                
    # save parameters every eval_epoch
    def save(self, it):
        if self.cfg['training']['local_rank'] == 0:
            save_path = os.path.join(self.cfg['training']['save_dir'], 'checkpoints')
            os.makedirs(save_path, exist_ok=True)
            gen_path = os.path.join(save_path, 'gen_{}.pth'.format(str(it).zfill(5)))
            opt_path = os.path.join(save_path, 'opt_{}.pth'.format(str(it).zfill(5)))
            print('\nsaving model to {} ...'.format(gen_path))
            if isinstance(self.netG, torch.nn.DataParallel) or isinstance(self.netG, DDP):
                netG = self.netG.module
            else:
                netG = self.netG
            torch.save({'netG': netG.state_dict()}, gen_path)
            torch.save({'epoch': self.epoch, 
                        'optimG': self.optimG.state_dict()}, opt_path)


       
    def train(self):
        print('start training')
        while True:
            self.epoch += 1
            self._train_epoch()
            self._valid_epoch()
    
            if self.epoch > self.cfg['training']['epoch']:
                break
        print('\nEnd training....')

