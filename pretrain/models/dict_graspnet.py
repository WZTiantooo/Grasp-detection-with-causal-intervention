""""""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import MinkowskiEngine as ME

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.append(ROOT_DIR)

from models.backbone_resunet14 import MinkUNet14D
from models.modules import ApproachNet, GraspableNet, CloudCrop, SWADNet, SceneNet
from loss_utils import GRASP_MAX_WIDTH, NUM_VIEW, NUM_ANGLE, NUM_DEPTH, GRASPNESS_THRESHOLD, M_POINT
from label_generation import process_grasp_labels, match_grasp_view_and_label, batch_viewpoint_params_to_matrix
from pointnet2.pointnet2_utils import furthest_point_sample, gather_operation


class DictGraspNet(nn.Module):
    def __init__(self, cylinder_radius=0.05, seed_feat_dim=512, is_training=True):
        super().__init__()
        self.is_training = is_training
        self.seed_feature_dim = seed_feat_dim
        self.num_depth = NUM_DEPTH
        self.num_angle = NUM_ANGLE
        self.M_points = M_POINT
        self.num_view = NUM_VIEW

        self.backbone = MinkUNet14D(in_channels=3, out_channels=self.seed_feature_dim, D=3)#处理输入的点云
        self.scenepred=SceneNet(seed_feature_dim=self.seed_feature_dim, num_classes=100)

    def forward(self, end_points):
        seed_xyz = end_points['point_clouds']  # use all sampled point cloud, B*Ns*3
        B, point_num, _ = seed_xyz.shape  # batch _size
        # point-wise features
        coordinates_batch = end_points['coors']
        features_batch = end_points['feats']
        mink_input = ME.SparseTensor(features_batch, coordinates_batch)
        seed_features = self.backbone(mink_input).F#输出mink_input的类型是minkowski的sparseTensor,用.F获取稀疏张量中对应非空点的特征值(N,C)
        #这一步经过self.backbone处理之后在end_points中添加任何输出仅仅将处理后得到的特征保存到了seed_features中
        seed_features = seed_features[end_points['quantize2original']].view(B, point_num, -1).transpose(1, 2)#
        #形状为(B,C,point_num),B是batch_size,C是特征的维度即seed_feat_dim
        #为什么第三个维度刚好等于point_num呢?
        #因为经过稀疏卷积处理之后，特征中保存的实际上是每个体素对应的seed_feature_dim维度的特征，
        #再根据每个点对应的体素关系，将体素的特征作为点的特征
        seed_features=seed_features.mean(dim=2)#这里传入的是池化的特征(B,Dim)
        end_points,scene_feature = self.scenepred(seed_features, end_points)

        return end_points,scene_feature


def pred_decode(end_points):
    batch_size = len(end_points['point_clouds'])
    grasp_preds = []
    for i in range(batch_size):
        grasp_center = end_points['xyz_graspable'][i].float()#采样后的点的坐标

        grasp_score = end_points['grasp_score_pred'][i].float()## B * num_seed * num angle * num_depth，网络中的结果
        grasp_score = grasp_score.view(M_POINT, NUM_ANGLE*NUM_DEPTH)
        grasp_score, grasp_score_inds = torch.max(grasp_score, -1)  # [M_POINT]，所有角度和接近深度中分数最高的点
        grasp_score = grasp_score.view(-1, 1)
        #以下是并根据索引计算出分数最高的抓取对应的角度和深度
        grasp_angle = (grasp_score_inds // NUM_DEPTH) * np.pi / 12
        grasp_depth = (grasp_score_inds % NUM_DEPTH + 1) * 0.01
        grasp_depth = grasp_depth.view(-1, 1)#(B * num_seed,1)
        grasp_width = 1.2 * end_points['grasp_width_pred'][i] / 10.
        grasp_width = grasp_width.view(M_POINT, NUM_ANGLE*NUM_DEPTH)#
        grasp_width = torch.gather(grasp_width, 1, grasp_score_inds.view(-1, 1))
        grasp_width = torch.clamp(grasp_width, min=0., max=GRASP_MAX_WIDTH)#把一个张量压到最大值和最小值中间

        approaching = -end_points['grasp_top_view_xyz'][i].float()
        grasp_rot = batch_viewpoint_params_to_matrix(approaching, grasp_angle)
        grasp_rot = grasp_rot.view(M_POINT, 9)

        # merge preds
        grasp_height = 0.02 * torch.ones_like(grasp_score)#0.02作为默认的抓取高度
        obj_ids = -1 * torch.ones_like(grasp_score)#默认值为-1，表示还不知道当前的物体ID
        grasp_preds.append(
            torch.cat([grasp_score, grasp_width, grasp_height, grasp_depth, grasp_rot, grasp_center, obj_ids], axis=-1))#为什么在最后一个维度平接
    return grasp_preds
