import argparse
import numpy as np
import os
import json 
from datetime import datetime
import torch
import torch.multiprocessing as mp
import importlib
from utils.tools import load_yaml, save_config_to_yaml
import os
import torch
import torch.multiprocessing as mp

import sys
import warnings

warnings.filterwarnings("ignore")

def main_worker(id, ngpus_per_node, cfg):
    cfg['training']['local_rank'] = cfg['training']['global_rank'] = id
    if cfg['training']['distributed']:
        torch.cuda.set_device(cfg['training']['local_rank'])
        print(f"using GPU {cfg['training']['world_size']}-{cfg['training']['global_rank']} for training")
        torch.distributed.init_process_group(
            backend='nccl', world_size=cfg['training']['world_size'], 
            rank=cfg['training']['local_rank'],group_name='mtorch')

    trainer = importlib.import_module('trains.'+ cfg['model']['trainer_name']).Trainer(cfg)
    trainer.train()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='./configs/unfold.yaml')
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    
    args = parse_args()
    cfg = load_yaml(args.cfg)
    

    current_time = datetime.now()
    formatted_time = current_time.strftime("%Y-%m-%d-%H-%M-%S")
    cfg['project']['time'] = formatted_time
    cfg['training']['save_dir'] = os.path.join(cfg['training']['base_save_dir'],f"exp_{cfg['project']['time']}")
    os.makedirs(cfg['training']['save_dir'],exist_ok=True)
    save_config_to_yaml(config=cfg,
                        file_path=os.path.join(cfg['training']['save_dir'], 'config.yaml'))

    torch.manual_seed(cfg['training']['seed'])
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    # setup distributed parallel training environments
    ngpus_per_node = torch.cuda.device_count()
    print('ngpus_per_node is',ngpus_per_node)

    if ngpus_per_node > 1:
        cfg['training']['world_size'] = ngpus_per_node
        cfg['training']['distributed'] = True
        mp.spawn(main_worker, nprocs=ngpus_per_node,
                 args=(ngpus_per_node, cfg))
    else:
        cfg['training']['world_size'] = 1
        cfg['training']['distributed'] = False
        main_worker(0, 1, cfg)