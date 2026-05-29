import os
import sys
import numpy as np
from datetime import datetime
import argparse

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

#分布式
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.cuda.amp import GradScaler 
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(ROOT_DIR, 'pointnet2'))
sys.path.append(os.path.join(ROOT_DIR, 'utils'))
sys.path.append(os.path.join(ROOT_DIR, 'models'))
sys.path.append(os.path.join(ROOT_DIR, 'dataset'))

from models.graspnet import GraspNet
from models.loss import get_loss
from dataset.graspnet_dataset import SceneDataset, minkowski_collate_fn

parser = argparse.ArgumentParser()
parser.add_argument('--dataset_root', default='/raid/wlc/graspnet')
parser.add_argument('--camera', default='realsense', help='Camera split [realsense/kinect]')
parser.add_argument('--checkpoint_path', help='Model checkpoint path', default=None)
parser.add_argument('--model_name', type=str, default=None)
parser.add_argument('--log_dir', default='logs/pretrainlog3')
parser.add_argument('--num_point', type=int, default=15000, help='Point Number [default: 20000]')
parser.add_argument('--seed_feat_dim', default=512, type=int, help='Point wise feature dim')
parser.add_argument('--voxel_size', type=float, default=0.005, help='Voxel Size to process point clouds ')
parser.add_argument('--max_epoch', type=int, default=15, help='Epoch to run [default: 18]')
parser.add_argument('--batch_size', type=int, default=4, help='Batch Size during training [default: 2]')
parser.add_argument('--learning_rate', type=float, default=0.001, help='Initial learning rate [default: 0.001]')
parser.add_argument('--resume', action='store_true', default=False, help='Whether to resume from checkpoint')
parser.add_argument("--local_rank", type=int ,default=-1)
parser.add_argument("--mode", default = 'extract',help="the mode of [extract, pretrain]")
cfgs = parser.parse_args()
# ------------------------------------------------------------------------- GLOBAL CONFIG BEG
#多进程初始化
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

os.makedirs(cfgs.log_dir,exist_ok=True)

EPOCH_CNT = 0
DEFAULT_CHECKPOINT_PATH = os.path.join(cfgs.log_dir, 'checkpoint.tar')
CHECKPOINT_PATH = cfgs.checkpoint_path if cfgs.checkpoint_path is not None and cfgs.resume else DEFAULT_CHECKPOINT_PATH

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

if cfgs.mode == 'pretrain':#预训练的数据集不需要抓取标签
    TRAIN_DATASET = SceneDataset(cfgs.dataset_root,camera=cfgs.camera,num_points=cfgs.num_point, voxel_size=cfgs.voxel_size, augment=True)
    print('train dataset length: ', len(TRAIN_DATASET))
    TRAIN_DATALOADER = DataLoader(TRAIN_DATASET, batch_size=cfgs.batch_size, shuffle=True,
            num_workers=4, worker_init_fn=my_worker_init_fn, collate_fn=minkowski_collate_fn)
#TRAIN_DATALOADER = DataLoader(TRAIN_DATASET, batch_size=cfgs.batch_size, shuffle=True,
#                              num_workers=0, worker_init_fn=my_worker_init_fn, collate_fn=minkowski_collate_fn)
    print('train dataloader length: ', len(TRAIN_DATALOADER))
    net = GraspNet(seed_feat_dim=cfgs.seed_feat_dim, is_training=True)
if cfgs.mode == 'extract':
    EXTRACT_DATASET = SceneDataset(cfgs.dataset_root, camera=cfgs.camera, num_points=cfgs.num_point, voxel_size=cfgs.voxel_size, augment=False)
    print('extract dataset length: ', len(EXTRACT_DATASET))
    EXTRACT_DATALOADER = DataLoader(EXTRACT_DATASET, batch_size=cfgs.batch_size, shuffle=False,
                    num_workers=4, worker_init_fn=my_worker_init_fn, collate_fn=minkowski_collate_fn)

    print('extract dataloader length: ', len(EXTRACT_DATALOADER))
    net = GraspNet(seed_feat_dim=cfgs.seed_feat_dim, is_training=False)
device = torch.device("cuda:0")
net.to(device)
optimizer = optim.Adam(net.parameters(), lr=cfgs.learning_rate)
start_epoch = 0
if os.path.exists(CHECKPOINT_PATH):
    checkpoint = torch.load(CHECKPOINT_PATH)
    net.load_state_dict(checkpoint['model_state_dict'])
    start_epoch = checkpoint['epoch']
    log_string("-> loaded checkpoint %s (epoch: %d)" % (CHECKPOINT_PATH, start_epoch))
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

# TensorBoard Visualizers
TRAIN_WRITER = SummaryWriter(os.path.join(cfgs.log_dir, 'train'))

def get_current_lr(epoch):
    lr = cfgs.learning_rate
    lr = lr * (0.95 ** epoch)
    return lr


def adjust_learning_rate(optimizer, epoch):
    lr = get_current_lr(epoch)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def extract():
    net.eval()
    feature_list = []
    all_features=[]
    i=0
    for batch_idx, batch_data_label in enumerate(EXTRACT_DATALOADER):
        for key in batch_data_label:
            if 'list' in key:
                for i in range(len(batch_data_label[key])):
                    for j in range(len(batch_data_label[key][i])):
                        batch_data_label[key][i][j] = batch_data_label[key][i][j].to(device)
            else:
                if isinstance(batch_data_label[key], torch.Tensor):
                    batch_data_label[key] = batch_data_label[key].to(device)
        with torch.no_grad():
            feature, end_points, FPS_feature = net(batch_data_label)
            feature = feature.detach().cpu()#代表池化后的场景特征
            FPS_feature = FPS_feature.detach().cpu()#代表点云中采样M个点的特征
            if batch_idx%10 == 0:
                print(f"{i} prosess 10 batchs")
                i=i+1
        feature_list.append(feature)
        all_features.append(FPS_feature) 
    print(f"save zdict feature")
    feature = torch.cat(feature_list, dim=0).numpy()
    fps_feature = torch.cat(all_features,dim=0).numpy()
    print(feature.shape, fps_feature.shape)
    feature_save_path=os.path.join(os.path.dirname(cfgs.log_dir),'z_dict_pro','feature.npy')
    os.makedirs(os.path.dirname(feature_save_path),exist_ok=True)
    np.save(feature_save_path,feature)
    fpsfeature_save_path=os.path.join(os.path.dirname(cfgs.log_dir),'z_dict_pro','fpsfeature.npy')
    np.save(fpsfeature_save_path,fps_feature)

def train_one_epoch():
    stat_dict = {}  # collect statistics
    adjust_learning_rate(optimizer, EPOCH_CNT)
    net.train()
    batch_interval = 20
    feature_list=[]
    for batch_idx, batch_data_label in enumerate(TRAIN_DATALOADER):
        for key in batch_data_label:
            if 'list' in key:
                for i in range(len(batch_data_label[key])):
                    for j in range(len(batch_data_label[key][i])):
                        batch_data_label[key][i][j] = batch_data_label[key][i][j].to(device)
            else:
                if isinstance(batch_data_label[key], torch.Tensor):
                    batch_data_label[key] = batch_data_label[key].to(device)
        
        feature,end_points, FPS_feature = net(batch_data_label)
        #feature_list.append(feature.detach().cpu())
        #if batch_idx%interval ==interval-1:
        #    index=batch_idx//interval
        #    print(f"save zdict feature:{index}")
        #    feature_tensor=torch.cat(feature_list,dim=0)
        #    feature_save_path=os.path.join(cfgs.log_dir,'zdict',f'zdict_{index}.npy')
        #    os.makedirs(os.path.dirname(feature_save_path),exist_ok=True)
        #    np.save(feature_save_path,np.array(feature_tensor))
        #    feature_list.clear()
        loss, end_points = get_loss(end_points)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        for key in end_points:
            if 'loss' in key or 'acc' in key or 'prec' in key or 'recall' in key or 'count' in key:
                if key not in stat_dict:
                    stat_dict[key] = 0
                stat_dict[key] += end_points[key].item()

        if (batch_idx + 1) % batch_interval == 0:
            log_string(' ----epoch: %03d  ---- batch: %03d ----' % (EPOCH_CNT, batch_idx + 1))
            for key in sorted(stat_dict.keys()):
                TRAIN_WRITER.add_scalar(key, stat_dict[key] / batch_interval,
                                        (EPOCH_CNT * len(TRAIN_DATALOADER) + batch_idx) * cfgs.batch_size)
                log_string('mean %s: %f' % (key, stat_dict[key] / batch_interval))
                stat_dict[key] = 0


def train(start_epoch):
    global EPOCH_CNT
    for epoch in range(start_epoch, cfgs.max_epoch):
        EPOCH_CNT = epoch
        log_string('**** EPOCH %03d ****' % epoch)
        log_string('Current learning rate: %f' % (get_current_lr(epoch)))
        log_string(str(datetime.now()))
        # Reset numpy seed.
        # REF: https://github.com/pytorch/pytorch/issues/5059
        train_one_epoch()
        save_dict = {'epoch': epoch + 1,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'model_state_dict': net.state_dict()}
        torch.save(save_dict, os.path.join(cfgs.log_dir,'checkpoint.tar'))


if __name__ == '__main__':
    if cfgs.mode == 'pretrain':
         train(start_epoch)
    else:
        extract()
