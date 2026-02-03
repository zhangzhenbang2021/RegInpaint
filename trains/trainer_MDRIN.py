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
import sys
from utils.tools import set_seed,set_device
from utils.loss import AdversarialLoss
from datasets.dataset_inpainting import LoadData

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
        self.adversarial_loss = set_device(AdversarialLoss(type=self.cfg['training']['gan_type']))
        self.l1_loss = nn.L1Loss()

        net = importlib.import_module('models.'+cfg['model']['model_name'])
        self.netG = set_device(net.Framework(cfg['model']['start_ch']))
        self.netD = set_device(net.Discriminator(use_sigmoid=cfg['training']['gan_type'] != 'hinge'))
        print('use_sigmod: ',cfg['training']['gan_type'] != 'hinge')
        self.optimG = torch.optim.Adam(self.netG.parameters(), lr=float(self.cfg['training']['lr']), 
                                       betas=(self.cfg['training']['beta1'], self.cfg['training']['beta2']))
        self.optimD = torch.optim.Adam(self.netD.parameters(), lr=float(self.cfg['training']['lr']), 
                                       betas=(self.cfg['training']['beta1'], self.cfg['training']['beta2']))

        self.load()
        
        if self.cfg['training']['distributed']:
            self.netG = DDP(self.netG, device_ids=[self.cfg['training']['local_rank']], output_device=self.cfg['training']['local_rank'], 
                            broadcast_buffers=True, find_unused_parameters=True)
            self.netD = DDP(self.netD, device_ids=[self.cfg['training']['local_rank']], output_device=self.cfg['training']['local_rank'], 
                            broadcast_buffers=True, find_unused_parameters=True)
            

    # process input and calculate loss every training epoch
    def _train_epoch(self):
        
        if self.cfg['training']['distributed']:
                self.train_sampler.set_epoch(self.epoch)
                
        self.adjust_learning_rate()
        record_hole_loss = 0
        record_fill_loss = 0
        record_dis_loss = 0
        record_dis_fake_loss = 0
        record_gen_loss = 0
        record_gen_model_loss = 0
        
        for i_batch, data_blob in enumerate(self.train_loader):
            self.iteration += 1 
            
            self.netG.train()
            self.netD.train()
            
            image1 = data_blob['forward']   
            image3 = data_blob['backward']
            image2 = data_blob['gt']  
            image2_sff = data_blob['sff']
            mask2 = data_blob['mask'] 
            image1,image2,image3,image2_sff,mask2 = set_device([image1,image2,image3,image2_sff,mask2])

            image2_rec = self.netG(image1, image3, image2_sff, mask2)
            if self.cfg['training']['comp_img']:
                comp_img = mask2*image2_sff + (1-mask2)*image2_rec

            gen_loss = 0
            dis_loss = 0       
            # image discriminator loss
            dis_real_feat = self.netD(image2)    
            if self.cfg['training']['comp_img']: 
                dis_fake_feat = self.netD(comp_img.detach())     
            else:
                dis_fake_feat = self.netD(image2_rec.detach())  
            dis_real_loss = self.adversarial_loss(dis_real_feat, True, True)
            dis_fake_loss = self.adversarial_loss(dis_fake_feat, False, True)
            dis_loss += (dis_real_loss + dis_fake_loss) / 2.0
            
            self.optimD.zero_grad()
            dis_loss.backward()
            self.optimD.step()

            # generator adversarial loss
            
            if self.cfg['training']['comp_img']: 
                gen_fake_feat = self.netD(comp_img) 
            else:
                gen_fake_feat = self.netD(image2_rec)  
                
            gen_fake_loss = self.adversarial_loss(gen_fake_feat, True, False) 
            gen_loss += gen_fake_loss * self.cfg['training']['adv_weight']
            
            # generator l1 loss
            recon_gen_loss = gen_fake_loss * self.cfg['training']['adv_weight']
            recon_hole_loss = self.l1_loss(image2_rec*(1-mask2), image2*(1-mask2))/torch.mean((1-mask2))
            recon_fill_loss = self.l1_loss(image2_rec*mask2, image2*mask2)/torch.mean(mask2)
            gen_loss += 6*recon_hole_loss + 1*recon_fill_loss
            
            self.optimG.zero_grad()
            gen_loss.backward()
            self.optimG.step()      

            record_hole_loss += recon_hole_loss * 6
            record_fill_loss += recon_fill_loss * 1
            record_gen_model_loss += recon_gen_loss
            record_gen_loss += gen_loss

            record_dis_fake_loss += dis_fake_loss
            record_dis_loss += dis_loss
            
            #save_image
            if self.cfg['training']['local_rank'] == 0 and i_batch % self.cfg['training']['img_save_freq'] == 0:
                inpaint_save_path = os.path.join(self.cfg['training']['save_dir'],'train_img_save_dir')
                os.makedirs(inpaint_save_path,exist_ok=True)
                self.save_img(image1.cpu(),image2.cpu(),image3.cpu(),
                          image2_rec.cpu(),image2_sff.cpu(),inpaint_save_path,self.epoch,i_batch)
                

        self.save(self.epoch)

        if self.cfg['training']['local_rank'] == 0:
            log_txt_path = os.path.join(self.cfg['training']['save_dir'], 'train_loss.txt')
            with open(log_txt_path, 'a') as f:
                f.write(f"Epoch: {self.epoch}, lr: {self.optimG.param_groups[0]['lr']}, "
                        f"Hole Loss: {record_hole_loss.item() * self.cfg['training']['batch_size'] / len(self.train_dataset):.4f}, "
                        f"Fill Loss: {record_fill_loss.item() * self.cfg['training']['batch_size'] / len(self.train_dataset):.4f}, "
                        f"Gen Loss: {record_gen_loss.item() * self.cfg['training']['batch_size'] / len(self.train_dataset):.4f}, "
                        f"Dis Loss: {record_dis_loss.item() * self.cfg['training']['batch_size'] / len(self.train_dataset):.4f}, "
                        f"Dis Fake Loss: {record_dis_fake_loss.item() * self.cfg['training']['batch_size'] / len(self.train_dataset):.4f}, "
                        f"Gen Model Loss: {record_gen_model_loss.item() * self.cfg['training']['batch_size'] / len(self.train_dataset):.4f}\n")
            
    def _valid_epoch(self):
        if self.cfg['training']['distributed']:
            self.vaild_sampler.set_epoch(self.epoch)
                
        record_hole_loss = 0
        record_fill_loss = 0
        record_dis_loss = 0
        record_dis_fake_loss = 0
        record_gen_loss = 0
        record_gen_model_loss = 0
        
        self.netG.eval()
        self.netD.eval()

        with torch.no_grad(): 
            for i_batch, data_blob in enumerate(self.vaild_loader):
                self.iteration += 1

                image1 = data_blob['forward']
                image3 = data_blob['backward']
                image2 = data_blob['gt']
                image2_sff = data_blob['sff']
                mask2 = data_blob['mask']
                image1, image2, image3, image2_sff, mask2 = set_device([image1, image2, image3, image2_sff, mask2])

                image2_rec = self.netG(image1, image3, image2_sff, mask2)

                gen_loss,dis_loss = 0,0
 
                # image discriminator loss
                dis_real_feat = self.netD(image2)    
                dis_fake_feat = self.netD(image2_rec.detach())    
                dis_real_loss = self.adversarial_loss(dis_real_feat, True, True)
                dis_fake_loss = self.adversarial_loss(dis_fake_feat, False, True)
                dis_loss += (dis_real_loss + dis_fake_loss) / 2

                # generator adversarial loss
                gen_fake_feat = self.netD(image2_rec)  
                gen_fake_loss = self.adversarial_loss(gen_fake_feat, True, False) 
                gen_loss += gen_fake_loss * self.cfg['training']['adv_weight']
                
                recon_gen_loss = gen_fake_loss * self.cfg['training']['adv_weight']
                recon_hole_loss = self.l1_loss(image2_rec*(1-mask2), image2*(1-mask2))/torch.mean((1-mask2))
                recon_fill_loss = self.l1_loss(image2_rec*mask2, image2*mask2)/torch.mean(mask2)
                gen_loss += 6*recon_hole_loss + 1*recon_fill_loss
                
                            
                record_hole_loss += recon_hole_loss * 6
                record_fill_loss += recon_fill_loss * 1
                record_gen_model_loss += recon_gen_loss
                record_gen_loss += gen_loss
                
                record_dis_fake_loss += dis_fake_loss
                record_dis_loss += dis_loss
                
                if self.cfg['training']['local_rank'] == 0 and i_batch % (self.cfg['training']['img_save_freq']//10) == 0:
                    inpaint_save_path = os.path.join(self.cfg['training']['save_dir'], 'vaild_img_save_dir')
                    os.makedirs(inpaint_save_path, exist_ok=True)
                    self.save_img(image1.cpu(), image2.cpu(), image3.cpu(),
                                image2_rec.cpu(), image2_sff.cpu(), inpaint_save_path, self.epoch, i_batch)


        if self.cfg['training']['local_rank'] == 0:
            log_txt_path = os.path.join(self.cfg['training']['save_dir'], 'vaild_loss.txt')
            with open(log_txt_path, 'a') as f:
                f.write(f"Epoch: {self.epoch}, lr: {self.optimG.param_groups[0]['lr']}, "
                        f"Hole Loss: {record_hole_loss.item() * self.cfg['training']['batch_size'] / len(self.vaild_dataset):.4f}, "
                        f"Fill Loss: {record_fill_loss.item() * self.cfg['training']['batch_size'] / len(self.vaild_dataset):.4f}, "
                        f"Gen Loss: {record_gen_loss.item() * self.cfg['training']['batch_size'] / len(self.vaild_dataset):.4f}, "
                        f"Dis Loss: {record_dis_loss.item() * self.cfg['training']['batch_size'] / len(self.vaild_dataset):.4f}, "
                        f"Dis Fake Loss: {record_dis_fake_loss.item() * self.cfg['training']['batch_size'] / len(self.vaild_dataset):.4f}, "
                        f"Gen Model Loss: {record_gen_model_loss.item() * self.cfg['training']['batch_size'] / len(self.vaild_dataset):.4f}\n")
            
    # get current learning rate
    def get_lr(self,type='G'):
        if type == 'G':
            return self.optimG.param_groups[0]['lr']
        return self.optimD.param_groups[0]['lr']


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
            for param_group in self.optimD.param_groups:
                param_group['lr'] = lr_decay

                
    def save_img(self,image1,image2,image3,image2_rec,image2_sff,tmp_path,epoch,step):
        ''' image: (B,1,H,W)
            flow: (B,2,H,W)
        '''
        denormalize = transforms.Normalize(-1, 2)  
        # print(image1.size(),image2.size(),image3.size(),img_1_warp.size(),img_3_warp.size(),image2_rec.size(),image2_sff.size(),flow.size())
        # image1
        tmp = ((np.array(denormalize(image1[0]).data.numpy().squeeze()))*255).astype(np.uint8)
        tmp = np.asarray(tmp)  
        cv2.imwrite(os.path.join(tmp_path, 'img_'+str(epoch)+'_'+str(step)+'_'+'1.png'), tmp)
        # image2
        tmp = ((np.array(denormalize(image2[0]).data.numpy().squeeze()))*255).astype(np.uint8)
        tmp = np.asarray(tmp)  
        cv2.imwrite(os.path.join(tmp_path, 'img_'+str(epoch)+'_'+str(step)+'_'+'2.png'), tmp)
        # image2_sff
        tmp = ((np.array(denormalize(image2_sff[0]).data.numpy().squeeze()))*255).astype(np.uint8)
        tmp = np.asarray(tmp)  
        cv2.imwrite(os.path.join(tmp_path, 'img_'+str(epoch)+'_'+str(step)+'_'+'2_sff.png'), tmp)
        # image2_rec
        tmp = ((np.array(denormalize(image2_rec[0]).data.numpy().squeeze()))*255).astype(np.uint8)
        tmp = np.asarray(tmp)  
        cv2.imwrite(os.path.join(tmp_path, 'img_'+str(epoch)+'_'+str(step)+'_'+'2_rec.png'), tmp)
        # image3
        tmp = ((np.array(denormalize(image3[0]).data.numpy().squeeze()))*255).astype(np.uint8)
        tmp = np.asarray(tmp)  
        cv2.imwrite(os.path.join(tmp_path, 'img_'+str(epoch)+'_'+str(step)+'_'+'3.png'), tmp)
       



    # load net
    def load(self):
        if self.cfg['training']['pre_modelG'] != None:
            if self.cfg['training']['local_rank'] == 0:
                print('Loading model from {}...'.format(self.cfg['training']['pre_modelG']))
            data = torch.load(self.cfg['training']['pre_modelG'], map_location = lambda storage, loc: set_device(storage)) 
            self.netG.load_state_dict(data['netG'])
            data = torch.load(self.cfg['training']['pre_modelD'], map_location = lambda storage, loc: set_device(storage)) 
            self.netD.load_state_dict(data['netD'])
            data = torch.load(self.cfg['training']['pre_modelO'], map_location = lambda storage, loc: set_device(storage))
            self.optimG.load_state_dict(data['optimG'])
            self.optimD.load_state_dict(data['optimD'])
            # self.epoch = data['epoch']

        else:
            model_path = os.path.join(self.cfg['training']['save_dir'],'checkpoints')
            ckpts = [os.path.basename(i).split('.pth')[0] for i in glob.glob(os.path.join(model_path, '*.pth'))]
            ckpts.sort()
            latest_epoch = ckpts[-2] if len(ckpts)>1 else None
            
            if latest_epoch is not None:
                gen_path = os.path.join(model_path, 'gen_{}.pth'.format(str(latest_epoch).zfill(5)))
                dis_path = os.path.join(model_path, 'dis_{}.pth'.format(str(latest_epoch).zfill(5)))
                opt_path = os.path.join(model_path, 'opt_{}.pth'.format(str(latest_epoch).zfill(5)))
                if self.cfg['training']['local_rank'] == 0:
                    print('Loading model from {}...'.format(gen_path))
                data = torch.load(gen_path, map_location = lambda storage, loc: set_device(storage)) 
                self.netG.load_state_dict(data['netG'])
                data = torch.load(dis_path, map_location = lambda storage, loc: set_device(storage)) 
                self.netD.load_state_dict(data['netD'])
                data = torch.load(opt_path, map_location = lambda storage, loc: set_device(storage))
                self.optimG.load_state_dict(data['optimG'])
                self.optimD.load_state_dict(data['optimD'])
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
            dis_path = os.path.join(save_path, 'dis_{}.pth'.format(str(it).zfill(5)))
            opt_path = os.path.join(save_path, 'opt_{}.pth'.format(str(it).zfill(5)))
            print('\nsaving model to {} ...'.format(gen_path))
            if isinstance(self.netG, torch.nn.DataParallel) or isinstance(self.netG, DDP):
                netG = self.netG.module
                netD = self.netD.module
            else:
                netG = self.netG
                netD = self.netD
            torch.save({'netG': netG.state_dict()}, gen_path)
            torch.save({'netD': netD.state_dict()}, dis_path)
            torch.save({'epoch': self.epoch, 
                        'optimG': self.optimG.state_dict(),
                        'optimD': self.optimD.state_dict()}, opt_path)


       
    def train(self):
        print('start training')
        while True:
            self.epoch += 1
            self._train_epoch()
            self._valid_epoch()
    
            if self.epoch > self.cfg['training']['epoch']:
                break
        print('\nEnd training....')

