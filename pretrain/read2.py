#不太懂当时写这个用处是什么
import os
import sys
import numpy as np
from datetime import datetime
import argparse

from tqdm import tqdm
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import MinkowskiEngine as ME
from scipy.spatial import cKDTree
import collections.abc as container_abcs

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

from models.dict_graspnet import DictGraspNet
from models.loss import compute_scene_loss
from dataset.graspnet_dataset import GraspNetDataset, minkowski_collate_fn, load_grasp_labels

parser = argparse.ArgumentParser()
parser.add_argument('--dataset_root', default='/raid/wlc/graspnet')
parser.add_argument('--camera', default='realsense', help='Camera split [realsense/kinect]')
parser.add_argument('--checkpoint_path', help='Model checkpoint path', default=None)
parser.add_argument('--model_name', type=str, default=None)
parser.add_argument('--log_dir', default='logs/dict_log3')
parser.add_argument('--num_point', type=int, default=15000, help='Point Number [default: 20000]')
parser.add_argument('--seed_feat_dim', default=512, type=int, help='Point wise feature dim')
parser.add_argument('--voxel_size', type=float, default=0.005, help='Voxel Size to process point clouds ')
parser.add_argument('--max_epoch', type=int, default=11, help='Epoch to run [default: 18]')
parser.add_argument('--batch_size', type=int, default=4, help='Batch Size during training [default: 2]')
parser.add_argument('--learning_rate', type=float, default=0.001, help='Initial learning rate [default: 0.001]')
parser.add_argument('--resume', action='store_true', default=False, help='Whether to resume from checkpoint')
parser.add_argument("--local_rank", type=int ,default=-1)
cfgs = parser.parse_args()
# ------------------------------------------------------------------------- GLOBAL CONFIG BEG
#多进程初始化
os.environ["CUDA_VISIBLE_DEVICES"] = "7"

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

#设置随机种子
#grasp_labels = load_grasp_labels(cfgs.dataset_root)
#TRAIN_DATASET = GraspNetDataset(cfgs.dataset_root, grasp_labels=grasp_labels, camera=cfgs.camera, split='train',
#                                num_points=cfgs.num_point, voxel_size=cfgs.voxel_size,
#                                remove_outlier=True, augment=True, load_label=False)
#print('train dataset length: ', len(TRAIN_DATASET))
#TRAIN_DATALOADER = DataLoader(TRAIN_DATASET, batch_size=cfgs.batch_size, shuffle=False,
#            num_workers=4, worker_init_fn=my_worker_init_fn, collate_fn=minkowski_collate_fn)
#TRAIN_DATALOADER = DataLoader(TRAIN_DATASET, batch_size=cfgs.batch_size, shuffle=True,
#                              num_workers=0, worker_init_fn=my_worker_init_fn, collate_fn=minkowski_collate_fn)
#print('train dataloader length: ', len(TRAIN_DATALOADER))

net = DictGraspNet(seed_feat_dim=cfgs.seed_feat_dim, is_training=False)
device = torch.device("cuda:0")
net.to(device)
#optimizer = optim.Adam(net.parameters(), lr=cfgs.learning_rate)
start_epoch = 0
if os.path.exists(CHECKPOINT_PATH):
    checkpoint = torch.load(CHECKPOINT_PATH)
    net.load_state_dict(checkpoint['model_state_dict'])
    start_epoch = checkpoint['epoch']
    log_string("-> loaded checkpoint %s (epoch: %d)" % (CHECKPOINT_PATH, start_epoch))
    #optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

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


def train_one_epoch():
    stat_dict = {}  # collect statistics
#    adjust_learning_rate(optimizer, EPOCH_CNT)
    net.eval()
    with torch.no_grad():
        object_list=load_grasp_labels()
        num_points=3000
        voxel_size=0.005
        for i in tqdm(range(88), desc="Processing objects"):
            cloud_masked=object_list[i]
            if len(cloud_masked) >= num_points:
                idxs = np.random.choice(len(cloud_masked), num_points, replace=False)
            else:#当点云中点的大于规定的self.num_points,就随机选择对应数目的点；当小于时，就随机选择重复一些点，总之要使得点的数目等于self.num_points
                idxs1 = np.arange(len(cloud_masked))
                idxs2 = np.random.choice(len(cloud_masked), num_points - len(cloud_masked), replace=True)
                idxs = np.concatenate([idxs1, idxs2], axis=0)
            cloud_sampled = cloud_masked[idxs]

            ret_dict = [{
                    'point_clouds': cloud_sampled.astype(np.float32),
                    'coors': cloud_sampled.astype(np.float32) / voxel_size,
                    'feats': np.ones_like(cloud_sampled).astype(np.float32)
                    }]
            ret_dict=minkowski_collate_fn(ret_dict)
            for key in ret_dict:
                if 'list' in key:
                    for i in range(len(ret_dict[key])):
                        for j in range(len(ret_dict[key][i])):
                            ret_dict[key][i][j] = ret_dict[key][i][j].to(device)
                else:
                    ret_dict[key] = ret_dict[key].to(device)
            end_points,scene_feature = net(ret_dict)
            save_path= f'/raid/tianwz/Graspness/causal-graspness/zdict_object/obj_{i:03d}.npy'
            np.save(save_path,scene_feature.detach().cpu().numpy())
#        loss.backward()
#        optimizer.step()
#        optimizer.zero_grad()


def load_grasp_labels(root="/raid/wlc/graspnet"):
    obj_names = list(range(88))
    grasp_labels = {}
    for i, obj_name in enumerate(tqdm(obj_names, desc='Loading grasping labels...')):  # here align with label png
        label = np.load(os.path.join(root, 'grasp_label', '{}_labels.npz'.format(str(i).zfill(3))))
        grasp_labels[i] = label['points'].astype(np.float32)

    return grasp_labels

def minkowski_collate_fn(list_data):
    coordinates_batch_raw = [d["coors"] for d in list_data]
    features_batch_raw = [d["feats"] for d in list_data]#以上是原始数据中坐标数据和特征数据
    coordinates_all, feats_all = ME.utils.sparse_collate(coordinates_batch_raw, features_batch_raw)
    print(len(coordinates_all))
    coordinates_all_np = coordinates_all.cpu().numpy()
    coordinates_all_int=np.floor(coordinates_all_np).astype(np.int32)
    coordinates_all_int_tensor=torch.from_numpy(coordinates_all_int).to(coordinates_all.device)
    # coordinates_batch, features_batch, _, quantize2original = ME.utils.sparse_quantize(
    #     coordinates_batch, features_batch, return_index=True, return_inverse=True)
    inds = ME.utils.sparse_quantize(
            coordinates_all_int_tensor, feats_all, return_index=True
            )
    coords_unique=coordinates_all[inds]
    feats_unique = feats_all[inds]
    unique_coords_np = coords_unique.cpu().numpy().astype(np.float32)
    tree = cKDTree(unique_coords_np)
    _, quantize2original_np = tree.query(coordinates_all_np.astype(np.float32), k=1)
    quantize2original = torch.from_numpy(quantize2original_np).long().to(coordinates_all.device)
    res = {
            "coors": coords_unique,
            "feats": feats_unique,
            "quantize2original": quantize2original
            }
    def collate_fn_(batch):
        if type(batch[0]).__module__ == 'numpy':
            return torch.stack([torch.from_numpy(b) for b in batch], 0)
        elif isinstance(batch[0], container_abcs.Sequence):
            return [[torch.from_numpy(sample) for sample in b] for b in batch]
        elif isinstance(batch[0], container_abcs.Mapping):
            for key in batch[0]:
                if key == 'coors' or key == 'feats':
                    continue
                res[key] = collate_fn_([d[key] for d in batch])
        return res                                                                                                                        
    res = collate_fn_(list_data)
    return res

if __name__ == '__main__':
    train_one_epoch()
