# Basic Libraries
import os
import numpy as np
import math
import time

# PyTorch Libraries
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

# Config
from utils.arguments1 import cfgs

# Local Libraries
from models.economicgrasp import economicgrasp
from models.loss_economicgrasp import get_loss as get_loss_economicgrasp
from dataset.graspnet_dataset import GraspNetDataset, minkowski_collate_fn

# ----------- GLOBAL CONFIG ------------
# Epoch
EPOCH_CNT = 0

# Checkpoint path
CHECKPOINT_PATH = cfgs.checkpoint_path if cfgs.checkpoint_path is not None and cfgs.resume else None
# Logging
if not os.path.exists(cfgs.log_dir):
    os.makedirs(cfgs.log_dir)
LOG_FOUT = open(os.path.join(cfgs.log_dir, 'log_train.txt'), 'a')
LOG_FOUT.write(str(cfgs) + '\n')


def log_string(out_str):
    LOG_FOUT.write(out_str + '\n')
    LOG_FOUT.flush()
    print(out_str)


# Init datasets and dataloaders
def my_worker_init_fn(worker_id):
    np.random.seed(np.random.get_state()[1][0] + worker_id)
    pass


# Create Dataset and Dataloader
TRAIN_DATASET = GraspNetDataset(cfgs.dataset_root, camera=cfgs.camera, split='train',
                                voxel_size=cfgs.voxel_size, num_points=cfgs.num_point, remove_outlier=True,
                                augment=True)
print(len(TRAIN_DATASET))
TRAIN_DATALOADER = DataLoader(TRAIN_DATASET, batch_size=cfgs.batch_size, shuffle=True,
                              num_workers=2, worker_init_fn=my_worker_init_fn, collate_fn=minkowski_collate_fn)

# Init the model
net = economicgrasp(cfgs,seed_feat_dim=512, is_training=True)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
net.to(device)

# Load the Adam optimizer
optimizer = optim.Adam(net.parameters(), lr=cfgs.learning_rate, weight_decay=cfgs.weight_decay)

# Load checkpoint if there is any
start_epoch = 0

if CHECKPOINT_PATH is not None and os.path.isfile(CHECKPOINT_PATH):
    checkpoint = torch.load(CHECKPOINT_PATH)
    net.load_state_dict(checkpoint['model_state_dict'],strict=False)
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch']
    log_string("-> loaded checkpoint %s (epoch: %d)" % (CHECKPOINT_PATH, start_epoch))

#ZDICT=np.load("/raid/tianwz/Graspness/causal-graspness/zdict1.npy")
#ZDICT = np.load('/raid/tianwz/Graspness/pretrain/logs/kmeans_output/cluster_centers_20.npy')
#ZDICT = np.load('/raid/tianwz/Graspness/pretrain/logs/z_dict/kmeans_output/64_zdict.npy')
#ZDICT = np.load('/raid/tianwz/Graspness/pretrain/logs/z_dict/kmeans_output/centers_64.npy')
#ZDICT = np.load('/raid/tianwz/Graspness/pretrain/logs/z_dict/bestOut/zdict64/centers_64.npy')#最最最新版字典,拼接了场景的总体特征和显著点的特征
#ZDICT = ZDICT[:,0:512]
#print(ZDICT.shape)
#ZDICT = np.random.randn(88, 512).astype(np.float32) 
#np.save('/raid/tianwz/ECCV/causalEconomicGrasp/rad_dict.npy',ZDICT)
#ZDICT = torch.tensor(ZDICT, dtype=torch.float32, device='cuda')
#ZDICT = np.load('/raid/tianwz/Graspness/pretrain/logs/new_z_dict/zdict16/centers_16.npy')
#ZP = np.load('/raid/tianwz/Graspness/pretrain/logs/new_z_dict/zdict16/prob_16.npy')
if cfgs.camera == 'realsense':
    print('1')
    ZDICT = np.load('/raid/tianwz/Graspness/pretrain/logs/z_dict_pro/zdict{}/centers_{}.npy'.format(cfgs.zdict_size, cfgs.zdict_size))
    ZP = np.load('/raid/tianwz/Graspness/pretrain/logs/z_dict_pro/zdict{}/prob_{}.npy'.format(cfgs.zdict_size, cfgs.zdict_size))
else:
    ZDICT = np.load('/raid/tianwz/Graspness/pretrain/logs/new_z_dict/zdict{}/centers_{}.npy'.format(cfgs.zdict_size, cfgs.zdict_size))
    ZP = np.load('/raid/tianwz/Graspness/pretrain/logs/new_z_dict/zdict{}/prob_{}.npy'.format(cfgs.zdict_size, cfgs.zdict_size))
print(ZDICT.shape,ZP.shape)
#ZDICT = np.random.rand(64, 512)
#np.save('/raid/tianwz/randomzdict.npy',ZDICT)
ZDICT = torch.tensor(ZDICT, dtype=torch.float32, device='cuda')
ZP = torch.tensor(ZP, dtype=torch.float32, device='cuda')

#ZP = np.load('/raid/tianwz/Graspness/pretrain/logs/z_dict/kmeans_output/prob_64.npy')
#ZP = np.load('/raid/tianwz/Graspness/pretrain/logs/z_dict/bestOut/zdict64/prob_64.npy')#最最最新版字典对应的概率
#print(ZP.shape)
#ZP = torch.tensor(ZP, dtype=torch.float32, device='cuda')

# cosine learning rate decay
def get_current_lr(epoch):
    if epoch <10:
        lr = cfgs.learning_rate
        lr = lr * (math.cos(epoch / 10 * math.pi) + 1) * 0.5
    elif epoch == 10:
        lr = 0.00001
    else:
        #lr = 0.00002
        progress = (epoch - 10) / 5.0
        lr = 0.00002 * (1 - progress)
    return lr


def adjust_learning_rate(optimizer, epoch):
    lr = get_current_lr(epoch)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


# ------TRAINING BEGIN  ------------
def train_one_epoch():
    stat_dict = {}  # collect statistics
    adjust_learning_rate(optimizer, EPOCH_CNT)
    # set model to training mode
    net.train()
    batch_start_time = time.time()
    data_start_time = time.time()
    num_batches = len(TRAIN_DATALOADER)
    for batch_idx, batch_data_label in enumerate(TRAIN_DATALOADER):
        for key in batch_data_label:
            if 'list' in key:
                for i in range(len(batch_data_label[key])):
                    for j in range(len(batch_data_label[key][i])):
                        batch_data_label[key][i][j] = batch_data_label[key][i][j].to(device)
            else:
                batch_data_label[key] = batch_data_label[key].to(device)
        data_end_time = time.time()
        stat_dict['C: Data Time'] = data_end_time - data_start_time

        model_start_time = time.time()
        end_points, features = net(batch_data_label,ZDICT,ZP)
        model_end_time = time.time()
        stat_dict['C: Model Time'] = model_end_time - model_start_time
        end_points['epoch'] = EPOCH_CNT

        loss_start_time = time.time()
        # Compute loss and gradients, update parameters.
        loss, end_points = get_loss_economicgrasp(end_points)

        loss.backward()
        if (batch_idx + 1) % 1 == 0:
            optimizer.step()
            optimizer.zero_grad()
        loss_end_time = time.time()
        stat_dict['C: Loss Time'] = loss_end_time - loss_start_time

        # Accumulate statistics and print out
        for key in end_points:
            if 'A' in key or 'B' in key or 'C' in key or 'D' in key:
                if key not in stat_dict: stat_dict[key] = 0
                stat_dict[key] += end_points[key].item()

        batch_interval = 20

        if (batch_idx + 1) % batch_interval == 0:
            remain_batches = (cfgs.max_epoch - EPOCH_CNT) * num_batches - batch_idx - 1
            batch_time = time.time() - batch_start_time
            batch_start_time = time.time()
            stat_dict['C: Remain Time (h)'] = remain_batches * batch_time / 3600
            log_string(f' ---- epoch: {EPOCH_CNT},  batch: {batch_idx + 1} ----')
            for key in sorted(stat_dict.keys()):
                log_string(f'{key:<20}: {round(stat_dict[key] / batch_interval, 4):0<8}')
                stat_dict[key] = 0

        data_start_time = time.time()


def train(start_epoch):
    global EPOCH_CNT
    for epoch in range(start_epoch, cfgs.max_epoch):
        EPOCH_CNT = epoch
        log_string(f'**** EPOCH {epoch:<3} ****')
        log_string('Current learning rate: %f' % (get_current_lr(epoch)))

        np.random.seed()
        train_one_epoch()

        # Save checkpoint
        save_dict = {'epoch': epoch + 1,  # after training one epoch, the start_epoch should be epoch+1
                     'optimizer_state_dict': optimizer.state_dict(),
                     }
        try:  # with nn.DataParallel() the net is added as a submodule of DataParallel
            save_dict['model_state_dict'] = net.module.state_dict()
        except:
            save_dict['model_state_dict'] = net.state_dict()
        torch.save(save_dict, os.path.join(cfgs.log_dir, cfgs.model+'checkpoint' + '.tar'))


if __name__ == '__main__':
    train(start_epoch)
