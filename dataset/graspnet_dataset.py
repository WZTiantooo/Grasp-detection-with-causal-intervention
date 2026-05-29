import os
import sys
import numpy as np
import scipy.io as scio
from PIL import Image
import pdb

import torch
import collections.abc as container_abcs
from torch.utils.data import Dataset
from tqdm import tqdm

from utils.arguments import cfgs
from utils.data_utils import CameraInfo, transform_point_cloud, create_point_cloud_from_depth_image, \
    get_workspace_mask, remove_invisible_grasp_points

from scipy.spatial import cKDTree
import MinkowskiEngine as ME

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)


class GraspNetDataset(Dataset):
    def __init__(self, root, camera='kinect', split='train', num_points=20000,
                 voxel_size=0.005, remove_outlier=False, remove_invisible=True,
                 augment=False, load_label=True):
        self.root = root
        self.split = split
        self.voxel_size = voxel_size
        self.num_points = num_points
        self.remove_outlier = remove_outlier
        self.remove_invisible = remove_invisible
        self.camera = camera
        self.augment = augment
        self.load_label = load_label
        self.collision_labels = {}

        if split == 'train':
            self.sceneIds = list(range(100))
        elif split == 'test':
            self.sceneIds = list(range(100, 190))
        elif split == 'test_seen':
            self.sceneIds = list(range(100, 130))
        elif split == 'test_similar':
            self.sceneIds = list(range(130, 160))
        elif split == 'test_novel':
            self.sceneIds = list(range(160, 190))
        elif split == 'scene_1':
            self.sceneIds = [6, 8, 12, 23, 27, 30, 31, 38, 40, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 56, 70, 75, 77, 86, 88, 91, 95, 97]
        elif split == 'scene_2':
            self.sceneIds = [0,1,2,3,4,5,
                    7,9,10,11,13,14,
                    15,16,17,18,19,20,
                    21,22,24,25,26,28,
                    29,32,33,34,35,36,
                    37,39,41,42,53,54,
                    55,57,58,59,60,61,62,63,64,65,66,67,68,69,71,72,
                    73,74,76,78,79,80,
                    81,82,83,84,85,87,
                    89,90,92,93,94,96,98,99]
        self.sceneIds = ['scene_{}'.format(str(x).zfill(4)) for x in self.sceneIds]

        self.colorpath = []
        self.depthpath = []
        self.labelpath = []
        self.metapath = []
        self.scenename = []
        self.frameid = []
        self.graspnesspath = []

        self.grasp_labels = {}

        for x in tqdm(self.sceneIds, desc='Loading the scene data and its labels...'):
            for img_num in range(256):
                self.colorpath.append(os.path.join(root, 'scenes', x, camera, 'rgb', str(img_num).zfill(4) + '.png'))
                self.depthpath.append(os.path.join(root, 'scenes', x, camera, 'depth', str(img_num).zfill(4) + '.png'))
                self.labelpath.append(os.path.join(root, 'scenes', x, camera, 'label', str(img_num).zfill(4) + '.png'))
                self.metapath.append(os.path.join(root, 'scenes', x, camera, 'meta', str(img_num).zfill(4) + '.mat'))
                self.graspnesspath.append(os.path.join(root, 'graspness', x, camera, str(img_num).zfill(4) + '.npy'))
                self.scenename.append(x.strip())  # strip is for removing the space at the beginning and the end
                self.frameid.append(img_num)

            if self.load_label:
                if camera == 'realsense':
                    self.grasp_labels[x.strip()] = os.path.join(self.root, 'economic_grasp_label_300views', x + '_labels.npz')#realsense
                else:
                    self.grasp_labels[x.strip()] = os.path.join('/raid/tianwz/ECCV/kinect', 'economic_grasp_label_300views', x + '_labels.npz')#kinect

    def scene_list(self):
        return self.scenename

    def __len__(self):
        return len(self.depthpath)

    def augment_data(self, point_clouds, object_poses_list):
        # Flipping along the YZ plane
        if np.random.random() > 0.5:
            flip_mat = np.array([[-1, 0, 0],
                                 [0, 1, 0],
                                 [0, 0, 1]])
            point_clouds = transform_point_cloud(point_clouds, flip_mat, '3x3')
            for i in range(len(object_poses_list)):
                object_poses_list[i] = np.dot(flip_mat, object_poses_list[i]).astype(np.float32)

        return point_clouds, object_poses_list

    def __getitem__(self, index):
        if self.load_label:
            return self.get_data_label(index)
        else:
            return self.get_data(index)

    def get_data(self, index, return_raw_cloud=False):
        color = np.array(Image.open(self.colorpath[index]), dtype=np.float32) / 255.0
        depth = np.array(Image.open(self.depthpath[index]))
        seg = np.array(Image.open(self.labelpath[index]))

        # camera in
        meta = scio.loadmat(self.metapath[index])
        scene = self.scenename[index]
        try:
            intrinsic = meta['intrinsic_matrix']
            factor_depth = meta['factor_depth']
        except Exception as e:
            print(repr(e))
            print(scene)
        camera = CameraInfo(1280.0, 720.0, intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2],
                            factor_depth)
        #print(intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2])
        
        # generate cloud
        cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)

        # get valid points
        depth_mask = (depth > 0)
        seg_mask = (seg > 0)
        if self.remove_outlier:  # they are not the outliers, just the points far away from the objects
            camera_poses = np.load(os.path.join(self.root, 'scenes', scene, self.camera, 'camera_poses.npy'))
            align_mat = np.load(os.path.join(self.root, 'scenes', scene, self.camera, 'cam0_wrt_table.npy'))
            trans = np.dot(align_mat, camera_poses[self.frameid[index]])
            workspace_mask = get_workspace_mask(cloud, seg, trans=trans, organized=True, outlier=0.02)
            mask = (depth_mask & workspace_mask)
        else:
            mask = depth_mask
        cloud_masked = cloud[mask]
        color_masked = color[mask]
        seg_masked = seg[mask]
        if return_raw_cloud:
            return cloud_masked, color_masked

        # sample points
        if len(cloud_masked) >= self.num_points:
            idxs = np.random.choice(len(cloud_masked), self.num_points, replace=False)
        else:
            idxs1 = np.arange(len(cloud_masked))
            idxs2 = np.random.choice(len(cloud_masked), self.num_points - len(cloud_masked), replace=True)
            idxs = np.concatenate([idxs1, idxs2], axis=0)
        cloud_sampled = cloud_masked[idxs]
        color_sampled = color_masked[idxs]
        seg_sampled = seg_masked[idxs]

        ret_dict = {'feats': np.ones_like(cloud_sampled).astype(np.float32)}
        ret_dict['point_clouds'] = cloud_sampled.astype(np.float32)
        ret_dict['cloud_colors'] = color_sampled.astype(np.float32)
        ret_dict['coordinates_for_voxel'] = cloud_sampled.astype(np.float32) / self.voxel_size
        ret_dict['seg'] = seg_sampled.astype(np.float32)

        return ret_dict

    def get_data_label(self, index):
        color = np.array(Image.open(self.colorpath[index]), dtype=np.float32) / 255.0
        depth = np.array(Image.open(self.depthpath[index]))
        seg = np.array(Image.open(self.labelpath[index]))
        meta = scio.loadmat(self.metapath[index])
        scene = self.scenename[index]

        graspness = np.load(self.graspnesspath[index])  # already remove outliers
        try:
            obj_idxs = meta['cls_indexes'].flatten().astype(np.int32)
            poses = meta['poses']
            intrinsic = meta['intrinsic_matrix']
            factor_depth = meta['factor_depth']
        except Exception as e:
            print(repr(e))
            print(scene)
        camera = CameraInfo(1280.0, 720.0, intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2],
                            factor_depth)
        #print(intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2])
        # generate cloud
        # depth is in millimeters (mm), the transformed cloud is in meters (m).
        cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)

        # get valid points
        depth_mask = (depth > 0)
        if self.remove_outlier:  # they are not the outliers, just the points far away from the objects
            camera_poses = np.load(os.path.join(self.root, 'scenes', scene, self.camera, 'camera_poses.npy'))
            align_mat = np.load(os.path.join(self.root, 'scenes', scene, self.camera, 'cam0_wrt_table.npy'))
            trans = np.dot(align_mat, camera_poses[self.frameid[index]])
            workspace_mask = get_workspace_mask(cloud, seg, trans=trans, organized=True, outlier=0.02)
            mask = (depth_mask & workspace_mask)
        else:
            mask = depth_mask
        cloud_masked = cloud[mask]
        color_masked = color[mask]
        seg_masked = seg[mask]

        # sample points
        if len(cloud_masked) >= self.num_points:
            idxs = np.random.choice(len(cloud_masked), self.num_points, replace=False)
        else:
            idxs1 = np.arange(len(cloud_masked))
            idxs2 = np.random.choice(len(cloud_masked), self.num_points - len(cloud_masked), replace=True)
            idxs = np.concatenate([idxs1, idxs2], axis=0)
        cloud_sampled = cloud_masked[idxs]
        color_sampled = color_masked[idxs]
        seg_sampled = seg_masked[idxs]
        graspness_sampled = graspness[idxs]
        objectness_label = seg_sampled.copy()
        segmentation_label = objectness_label.copy()
        objectness_label[objectness_label > 1] = 1

        object_poses_list = []
        grasp_points_list = []
        grasp_rotations_list = []
        grasp_depth_list = []
        grasp_widths_list = []
        grasp_scores_list = []
        view_graspness_list = []
        top_view_index_list = []

        # load labels
        grasp_labels = np.load(self.grasp_labels[scene])

        points = grasp_labels['points']
        rotations = grasp_labels['rotations'].astype(np.int32)
        depth = grasp_labels['depth'].astype(np.int32)
        scores = grasp_labels['scores'].astype(np.float32) / 10.
        widths = grasp_labels['widths'].astype(np.float32) / 1000.
        topview = grasp_labels['topview'].astype(np.int32)
        view_graspness = grasp_labels['vgraspness'].astype(np.float32)
        pointid = grasp_labels['pointid']
        for i, obj_idx in enumerate(obj_idxs):
            object_poses_list.append(poses[:, :, i])
            grasp_points_list.append(points[pointid == i])
            grasp_rotations_list.append(rotations[pointid == i])
            grasp_depth_list.append(depth[pointid == i])
            grasp_scores_list.append(scores[pointid == i])
            grasp_widths_list.append(widths[pointid == i])
            view_graspness_list.append(view_graspness[pointid == i])
            top_view_index_list.append(topview[pointid == i])

        if self.augment:
            cloud_sampled, object_poses_list = self.augment_data(cloud_sampled, object_poses_list)

        ret_dict = {'feats': np.ones_like(cloud_sampled).astype(np.float32)}
        ret_dict['point_clouds'] = cloud_sampled.astype(np.float32)
        # [scene_points, 3 (coords)]
        ret_dict['cloud_colors'] = color_sampled.astype(np.float32)
        # [scene_points, 3 (rgb)]
        ret_dict['coordinates_for_voxel'] = cloud_sampled.astype(np.float32) / self.voxel_size
        # [scene_points, 3 (coords)]
        ret_dict['graspness_label'] = graspness_sampled.astype(np.float32)
        # [scene_points, 1 (graspness)]
        ret_dict['objectness_label'] = objectness_label.astype(np.int64)
        # [scene_points, 1 (objectness)]
        ret_dict['segmentation_label'] = segmentation_label.astype(np.int64)
        # [scene_points, 1 (objectness)]
        ret_dict['object_poses_list'] = object_poses_list
        # list has a length of objects amount, each has size [3, 4] (pose matrix)
        ret_dict['grasp_points_list'] = grasp_points_list
        # list has a length of objects amount, each has size [object_points, 3 (coordinate)]
        ret_dict['grasp_rotations_list'] = grasp_rotations_list
        # list has a length of objects amount, each has size [object_points, 60 (view)]
        ret_dict['grasp_depth_list'] = grasp_depth_list
        # list has a length of objects amount, each has size [object_points, 60 (view)]
        ret_dict['grasp_widths_list'] = grasp_widths_list
        # list has a length of objects amount, each has size [object_points, 60 (view)]
        ret_dict['grasp_scores_list'] = grasp_scores_list
        # list has a length of objects amount, each has size [object_points, 60 (view)]
        ret_dict['view_graspness_list'] = view_graspness_list
        # list has a length of objects amount, each has size [object_points, 300 (view graspness)]
        ret_dict['top_view_index_list'] = top_view_index_list
        # list has a length of objects amount, each has size [object_points, top views index]

        return ret_dict

def minkowski_collate_fn(list_data):
    # coordinates_batch, features_batch = ME.utils.sparse_collate([d["coors"] for d in list_data],
    #                                                             [d["feats"] for d in list_data])
    coordinates_batch_raw = [d["coordinates_for_voxel"] for d in list_data]
    features_batch_raw = [d["feats"] for d in list_data]#以上是原始数据中坐标数据和特征数据
    coordinates_all, feats_all = ME.utils.sparse_collate(coordinates_batch_raw, features_batch_raw)
    #print(len(coordinates_all))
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

def collate_fn(batch):
    if type(batch[0]).__module__ == 'numpy':
        return torch.stack([torch.from_numpy(b) for b in batch], 0)
    elif isinstance(batch[0], container_abcs.Mapping):
        return {key: collate_fn([d[key] for d in batch]) for key in batch[0]}
    elif isinstance(batch[0], container_abcs.Sequence):
        return [[torch.from_numpy(sample) for sample in b] for b in batch]

    raise TypeError("batch must contain tensors, dicts or lists; found {}".format(type(batch[0])))
