import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import pdb

from models.Bert_backbone1 import *
import libs.pointnet2.pytorch_utils as pt_utils
from libs.pointnet2.pointnet2_utils import CylinderQueryAndGroup, QueryAndGroup
from utils.loss_utils import generate_grasp_views, batch_viewpoint_params_to_matrix
from utils.arguments import cfgs


class GraspableNet(nn.Module):
    def __init__(self, seed_feature_dim):
        super().__init__()
        self.in_dim = seed_feature_dim
        self.conv_graspable = nn.Conv1d(self.in_dim, 3, 1)

    def forward(self, seed_features, end_points):
        graspable_score = self.conv_graspable(seed_features)  # [B, 3, 20000]
        end_points['objectness_score'] = graspable_score[:, :2]
        end_points['graspness_score'] = graspable_score[:, 2]
        return end_points

class CausalNetBN(nn.Module):
    def __init__(self, cfgs, dict_feature_dim=512):
        super().__init__()
        self.cfgs = cfgs
        self.more_linear = cfgs.more_linear
        self.feature_dim = cfgs.feature_dim
        self.dict_feature_dim = dict_feature_dim
        self.hidden_size =cfgs.hidden_size

        self.seed_linear = nn.Linear(self.feature_dim, cfgs.hidden_size)
        self.seed_norm = nn.LayerNorm(cfgs.hidden_size)

        self.do_before_linear = nn.Linear(self.dict_feature_dim, cfgs.hidden_size)
        self.do_layer_norm = nn.LayerNorm(cfgs.hidden_size)
        self.do_attn = BertAttention(cfgs) 

        self.do_after_linear = nn.Linear(cfgs.hidden_size, cfgs.hidden_size)
        self.after_linear = nn.Linear(cfgs.hidden_size, cfgs.hidden_size)
        
        self.after_norm1 = nn.LayerNorm(cfgs.hidden_size)
        self.after_norm2 = nn.LayerNorm(cfgs.hidden_size)

        if cfgs.do_add_method == 'door':
            self.sigmoid = nn.Sigmoid()
        elif cfgs.do_add_method == 'concat':
            self.do_concat_linear = nn.Linear(cfgs.hidden_size * 2, cfgs.hidden_size)

        self.ffn_norm = nn.LayerNorm(cfgs.hidden_size)
        self.after_causal_linear = nn.Linear(cfgs.hidden_size, cfgs.feature_dim)
        
        if self.more_linear:
            self.after_norm_extra = nn.LayerNorm(cfgs.feature_dim)
            self.after_linear_extra = nn.Linear(cfgs.feature_dim, cfgs.feature_dim)
        
        self.dropout = nn.Dropout(0.2)

    def forward(self, seed_features, z_dict, zp=None):
        # seed_features shape: (B, C, N)
        B, C, N = seed_features.shape
        residual_global = seed_features
        
        # [Important] 维度变换: (B, C, N) -> (B, N, C)
        # 这样才能通过 Linear 层
        x = seed_features.permute(0, 2, 1) 
        
        x = self.seed_linear(x) # (B, N, Hidden)
        x = self.seed_norm(x)
        residual_attn = x 

        if z_dict is not None:
            z_embeds = self.do_before_linear(z_dict)
            z_embeds = self.do_layer_norm(z_embeds)
            z_embeds = z_embeds.unsqueeze(0).repeat(B, 1, 1)

            if zp is not None:
                zp = zp.unsqueeze(-1)
            if not self.cfgs.with_zp:
                zp = None
            
            attn_out = self.do_attn(x, encoder_hidden_states=z_embeds, key_prob=zp)[0]

            if self.cfgs.do_add_method == 'add':
                z_proc = self.after_norm1(self.after_linear(attn_out))
                x_proc = self.after_norm2(self.do_after_linear(x))
                intervention = z_proc + x_proc
                x = residual_attn + self.dropout(intervention)
            
            elif self.cfgs.do_add_method == 'door':
                #aug_logit = self.after_norm1(self.after_linear(attn_out))
                #ori_logit = self.after_norm2(self.do_after_linear(x))
                #gate_weight = self.sigmoid(aug_logit + ori_logit)
                value = self.after_norm1(self.after_linear(attn_out))
                gate = F.silu(self.after_norm2(self.do_after_linear(x)))
                intervention = value * gate#intervention = torch.mul(gate_weight, aug_logit)
                x = residual_attn + self.dropout(intervention)
            
            elif self.cfgs.do_add_method == 'concat':
                cat_feat = torch.cat([x, attn_out], dim=-1) 
                intervention = self.do_concat_linear(cat_feat)
                x = residual_attn + self.dropout(intervention)
        else:
            x = residual_attn

        x = self.ffn_norm(x)
        out = self.after_causal_linear(x)

        if self.more_linear:
           out_res = out
           out = F.relu(out)
           out = self.after_norm_extra(out)
           out = self.after_linear_extra(out)
           out = out + out_res

        out = out.permute(0, 2, 1)

        if out.shape == residual_global.shape:
            out = residual_global + self.dropout(out)
        else:
            out = F.relu(out) 
            
        return out


class CausalNetPro(nn.Module):
    def __init__(self,cfgs):
        super().__init__()
        self.cfgs = cfgs
        self.more_linear = cfgs.more_linear
        self.more_newlinear = cfgs.more_newlinear
        self.feature_dim = cfgs.feature_dim
        self.dict_feature_dim = cfgs.dict_feature_dim
        self.seed_linear = nn.Linear(self.feature_dim, cfgs.hidden_size)
        self.seed_layer_norm = BertLayerNorm(cfgs.hidden_size, eps = 1e-12)
        self.do_before_linear = nn.Linear(cfgs.dict_feature_dim, cfgs.hidden_size)
        self.do_layer_norm = BertLayerNorm(cfgs.hidden_size, eps = 1e-12)
        self.do_attn = BertAttention(cfgs)
        self.do_after_linear = nn.Linear(cfgs.hidden_size, cfgs.hidden_size)
        self.after_linear = nn.Linear(cfgs.hidden_size, cfgs.hidden_size)
        self.do_concat_layernorm = BertLayerNorm(cfgs.hidden_size, eps = 1e-12)
        self.more_bn = cfgs.more_bn
        self.short_cut = cfgs.short_cut
        if cfgs.do_back_type == 'type_2':
            if cfgs.do_add_method == 'door':
                self.sigmoid = nn.Sigmoid()
            elif cfgs.do_add_method == 'concat':
                self.do_concat_linear = nn.Linear(cfgs.hidden_size*2,cfgs.hidden_size)
        self.after_causal_linear = nn.Linear(cfgs.hidden_size, cfgs.feature_dim)
        self.after_causal_bn = BertLayerNorm(cfgs.feature_dim, eps = 1e-12)
        if cfgs.more_linear:
            self.after_ln2 = BertLayerNorm(cfgs.feature_dim, eps = 1e-12)
            self.after_linear2 = nn.Linear(cfgs.feature_dim,cfgs.feature_dim)
            self.after_ln3 = BertLayerNorm(cfgs.feature_dim, eps = 1e-12)
            self.after_linear3 = nn.Linear(cfgs.feature_dim,cfgs.feature_dim)
        if cfgs.more_newlinear:
            self.after_ln2 = nn.BatchNorm1d(cfgs.feature_dim)#BertLayerNorm(cfgs.feature_dim, eps = 1e-12)
            self.after_linear2 = nn.Linear(cfgs.feature_dim,4*cfgs.feature_dim)
            self.after_ln3 = nn.BatchNorm1d(cfgs.feature_dim)#BertLayerNorm(cfgs.feature_dim, eps = 1e-12)
            self.after_linear3 = nn.Linear(4*cfgs.feature_dim,cfgs.feature_dim)

    def forward(self,seed_features,z_dict, zp=None):#混杂字典最初形状(100,512),这个100可以是任何数，seed_feature形状是(B,512,20000)，因为要用卷积神经网络对通道数512修改
        seed_features=seed_features.transpose(1,2)#(B,512,20000)--->B,20000,512
        B,_,_ = seed_features.shape
        seed_features=self.seed_layer_norm(self.seed_linear(seed_features))#B,20000,512--->B,20000,768
        if zp is not None:
            zp = zp.unsqueeze(-1)
        if z_dict is not None:
            if self.cfgs.do_back_type == 'type_1':
                z_embeds = self.do_layer_norm(self.do_before_linear(z_dict))#(64,768)
                #p_z = z_embeds*0.01
                #sum_z = torch.sum(p_z,1).unsqueeze(1)
                p_z = z_embeds*zp
                sum_z = torch.sum(p_z,dim=0).unsqueeze(0)
                sum_z = sum_z.unsqueeze(1)
                
                seed_features = self.after_linear(seed_features)+self.do_after_linear(sum_z)
                seed_features = self.do_concat_layernorm(seed_features)
            elif self.cfgs.do_back_type == 'type_2':
                z_embeds=self.do_layer_norm(self.do_before_linear(z_dict))#(100,512)--->100,768#这里如果报错的话就将形状转化为(B,100,768)
                z_embeds = z_embeds.unsqueeze(0).repeat(B, 1, 1)
                if not self.cfgs.with_zp:
                    zp = None
                    #print("Not using zp")
                #else:
                    #print(f"zp shape: {zp.shape}")
                z_embeds=self.do_attn(seed_features,encoder_hidden_states=z_embeds,key_prob = zp)[0]
                if self.cfgs.do_add_method == 'add':
                    z_embeds = self.after_linear(z_embeds)
                    seed_features = self.do_after_linear(seed_features)
                    seed_features=seed_features+z_embeds
                elif self.cfgs.do_add_method == 'door':
                        #print('has performed')
                    aug_weight = self.after_linear(z_embeds)
                    ori_weight = self.do_after_linear(seed_features)
                    weight = self.sigmoid(aug_weight+ori_weight)
                    seed_features = torch.mul(weight,z_embeds) + torch.mul((1-weight),seed_features)
                elif self.cfgs.do_add_method == 'concat':
                    print('has performed concat')
                    z_embeds = self.after_linear(z_embeds)
                    seed_features = self.do_after_linear(seed_features)
                    concat_embeds = torch.cat((seed_features,z_embeds),-1)
                    seed_features = self.do_concat_linear(concat_embeds)
                seed_features = self.do_concat_layernorm(seed_features)
        #到这里，形状是(B,20000,768),
        seed_features = self.after_causal_linear(seed_features)#这一层是为了投影到分类器可用的维度
        if self.more_bn:
            seed_features = self.after_causal_bn(seed_features)
        if self.more_newlinear:
            seed_features =  self.after_linear3(F.relu(self.after_linear2(seed_features)))
        if self.more_linear:
            seed_features_res =  F.relu(self.after_ln2(self.after_linear2(seed_features)))#(B,512,20000)
            seed_features = seed_features + self.after_ln3(self.after_linear3(seed_features_res))
        seed_features = seed_features.transpose(1,2)
        return seed_features

class CausalNet(nn.Module):
    def __init__(self,cfgs,h=100,w=512):#这里的h和w是混杂字典的形状为(h,w)
        super().__init__()
        self.seed_feature_dim=cfgs.seed_feature_dim
        self.pre_feature=nn.Sequential(nn.Conv1d(self.seed_feature_dim,cfgs.hidden_size,kernel_size=31,stride=202,padding=15),#(B,512,20000)进入此网络
                nn.ReLU(),
                BertLayerNorm(h,eps=1e-12))

        self.cfgs=cfgs
        self.dict_linear = nn.Linear(self.seed_feature_dim, cfgs.hidden_size)
        self.relu=nn.ReLU()
        self.dict_layer_norm = BertLayerNorm(cfgs.hidden_size, eps=1e-12)
        #self.pool = nn.AdaptiveAvgPool1d(1)#将输入的张量的维度自适应的调整为赋值，此处是1
        self.do_img_before_linear = nn.Linear(cfgs.hidden_size, cfgs.hidden_size)
        self.do_img_layer_norm = BertLayerNorm(cfgs.hidden_size, eps=1e-12)
        self.do_img_attn = BertAttention(cfgs)#batch_size,num_seed,hidden_size这个形状正好用注意力
        self.do_img_after_linear = nn.Linear(cfgs.hidden_size, cfgs.hidden_size)
        self.do_img_concat_layernorm = BertLayerNorm(cfgs.hidden_size, eps=1e-12)
        self.img_after_linear = nn.ConvTranspose1d(cfgs.hidden_size, self.seed_feature_dim,kernel_size=31, stride=202, padding=15,output_padding=1)

        if self.cfgs.do_add_method == 'door':
            self.aug_linear = nn.Linear(cfgs.hidden_size,1)
            self.ori_linear = nn.Linear(cfgs.hidden_size,1)
            self.sigmoid = nn.Sigmoid()

    def forward(self,seed_features,z_img_features):#把混杂字典转化为(B,100,768),特征(B,512,n)-->(B,768,n)(第一个用卷积神经网络)-->(B,768,100)-->transpose(B,100,768)
        seed_features=self.pre_feature(seed_features)#卷积层实现(B,512,15000)---->(B,768,100)
        seed_features=seed_features.transpose(1,2)#(B,100,768)
        B,n,_=seed_features.shape
        if z_img_features is not None:
            z_img_features=self.relu(self.dict_layer_norm(self.dict_linear(z_img_features)))#(100,768)
            z_img_features=z_img_features.unsqueeze(0).repeat(B,1,1)#(Batch_size,100,768)
            z_embeds = self.do_img_layer_norm(self.do_img_before_linear(z_img_features))#线性层处理混杂字典,z_img_featuresd的形状是(batch_size,num_clusters,feature_dim)
            #(batch_size,num_clusters,feature_dim)----->(batch_size,num_clusters,hidden_size)
            z_embeds=self.do_img_attn(seed_features,encoder_hidden_states=z_embeds)[0]
            if self.cfgs.do_add_method == 'add':
                seed_features=seed_features+z_embeds
            elif self.cfgs.do_add_method == 'door':
                aug_weight = self.aug_linear(z_embeds)
                ori_weight = self.ori_linear(seed_features)
                weight = self.sigmoid(aug_weight+ori_weight)
                seed_features = torch.mul(weight,z_embeds) + torch.mul((1-weight),seed_features)
        seed_features=self.do_img_concat_layernorm(seed_features)
        seed_features=seed_features.transpose(1,2)
        seed_features=self.img_after_linear(seed_features)#(B,768,100)-->(B,512,15000)
        return seed_features

class ViewNet(nn.Module):
    def __init__(self, num_view, seed_feature_dim, is_training=True):
        super().__init__()
        self.num_view = num_view
        self.in_dim = seed_feature_dim
        self.is_training = is_training
        self.conv1 = nn.Conv1d(self.in_dim, self.in_dim, 1)
        self.conv2 = nn.Conv1d(self.in_dim, self.num_view, 1)

    def forward(self, seed_features, end_points):
        B, _, num_seed = seed_features.size()
        res_features = F.relu(self.conv1(seed_features), inplace=True)
        features = self.conv2(res_features)
        view_score = features.transpose(1, 2).contiguous()  # [B, 1024, 300]
        end_points['view_score'] = view_score

        if self.is_training:
            # normalize view graspness score to 0~1
            view_score_ = view_score.clone().detach()
            view_score_max, _ = torch.max(view_score_, dim=2)
            view_score_min, _ = torch.min(view_score_, dim=2)
            view_score_max = view_score_max.unsqueeze(-1).expand(-1, -1, self.num_view)
            view_score_min = view_score_min.unsqueeze(-1).expand(-1, -1, self.num_view)
            view_score_ = (view_score_ - view_score_min) / (view_score_max - view_score_min + 1e-8)

            top_view_inds = []
            for i in range(B):
                top_view_inds_batch = torch.multinomial(view_score_[i], 1, replacement=False)
                top_view_inds.append(top_view_inds_batch)
            top_view_inds = torch.stack(top_view_inds, dim=0).squeeze(-1) # [B, 1024]
        else:
            _, top_view_inds = torch.max(view_score, dim=2) # [B, 1024]

            top_view_inds_ = top_view_inds.view(B, num_seed, 1, 1).expand(-1, -1, -1, 3).contiguous()
            template_views = generate_grasp_views(self.num_view).to(features.device)  # [300, 3]
            template_views = template_views.view(1, 1, self.num_view, 3).expand(B, num_seed, -1, -1).contiguous()
            vp_xyz = torch.gather(template_views, 2, top_view_inds_).squeeze(2)  # [B, 1024, 3]
            vp_xyz_ = vp_xyz.view(-1, 3)
            batch_angle = torch.zeros(vp_xyz_.size(0), dtype=vp_xyz.dtype, device=vp_xyz.device)
            vp_rot = batch_viewpoint_params_to_matrix(-vp_xyz_, batch_angle).view(B, num_seed, 3, 3)
            end_points['grasp_top_view_xyz'] = vp_xyz
            end_points['grasp_top_view_rot'] = vp_rot

        end_points['grasp_top_view_inds'] = top_view_inds
        return end_points, res_features


class Cylinder_Grouping_Global_Interaction(nn.Module):
    def __init__(self, nsample, seed_feature_dim, cylinder_radius=0.05, hmin=-0.02, hmax=0.04):
        super().__init__()
        self.nsample = nsample
        self.in_dim = seed_feature_dim
        self.cylinder_radius = cylinder_radius
        mlps = [3 + self.in_dim, 256, 256]
        mlps2 = [3 + 256, 256, 256]

        self.grouper = CylinderQueryAndGroup(radius=cylinder_radius, hmin=hmin, hmax=hmax, nsample=nsample, use_xyz=True, normalize_xyz=True)
        self.mlps = pt_utils.SharedMLP(mlps, bn=True)
        # local interaction module
        self.local_interaction_module = AttentionModule(dim=3 + 256, n_head=1, msa_dropout=0.05)
        self.mlps2 = pt_utils.SharedMLP(mlps2, bn=True)

    def forward(self, seed_xyz_graspable, seed_features_graspable, vp_rot):
        coords = seed_xyz_graspable.transpose(-1, -2).unsqueeze(-1).expand(-1, -1, -1, self.nsample)
        grouped_feature = self.grouper(seed_xyz_graspable, seed_xyz_graspable, vp_rot, seed_features_graspable)
        new_features = self.mlps(grouped_feature)
        new_features = torch.cat([new_features, coords], dim=1).permute(0, 2, 3, 1).contiguous().view(-1, self.nsample, 256 + 3)
        new_features = self.local_interaction_module(new_features, new_features, new_features, mask=None)
        new_features = new_features.view(seed_xyz_graspable.shape[0], seed_xyz_graspable.shape[1], self.nsample, 3 + 256).permute(0, 3, 1, 2).contiguous()
        new_features = self.mlps2(new_features)
        new_features = F.max_pool2d(new_features, kernel_size=[1, new_features.size(3)])
        new_features = new_features.squeeze(-1)
        return new_features


class Grasp_Head_Local_Interaction(nn.Module):
    def __init__(self, num_angle, num_depth):
        super().__init__()
        self.num_angle = num_angle
        self.num_depth = num_depth

        self.conv_angle_feature = nn.Conv1d(256, 64, 1)
        self.conv_depth_feature = nn.Conv1d(256, 64, 1)
        self.conv_width_feature = nn.Conv1d(256, 64, 1)
        self.conv_score_feature = nn.Conv1d(256, 64, 1)

        # global interaction module
        self.global_interaction_module = AttentionModule(dim=64, n_head=1, msa_dropout=0.05)

        self.conv_angle = nn.Conv1d(64, num_angle + 1, 1)
        self.conv_depth = nn.Conv1d(64, num_depth + 1, 1)
        self.conv_width = nn.Conv1d(64, 1, 1)
        self.conv_score = nn.Conv1d(64, 6, 1)  # use classification for score learning

    def forward(self, vp_features, end_points):
        B, _, num_seed = vp_features.size()

        angle_features = self.conv_angle_feature(vp_features)
        depth_features = self.conv_depth_feature(vp_features)
        width_features = self.conv_width_feature(vp_features)
        score_features = self.conv_score_feature(vp_features)

        angle_features = angle_features.permute(0, 2, 1).contiguous().view(-1, 64).unsqueeze(1)
        depth_features = depth_features.permute(0, 2, 1).contiguous().view(-1, 64).unsqueeze(1)
        width_features = width_features.permute(0, 2, 1).contiguous().view(-1, 64).unsqueeze(1)
        score_features = score_features.permute(0, 2, 1).contiguous().view(-1, 64).unsqueeze(1)

        interaction_feature = torch.cat([angle_features, depth_features, width_features, score_features], dim=1)
        interaction_feature = self.global_interaction_module(interaction_feature, interaction_feature, interaction_feature, mask=None)

        angle_features = interaction_feature[:, 0, :].view(B, -1, 64).permute(0, 2, 1)
        depth_features = interaction_feature[:, 1, :].view(B, -1, 64).permute(0, 2, 1)
        width_features = interaction_feature[:, 2, :].view(B, -1, 64).permute(0, 2, 1)
        score_features = interaction_feature[:, 3, :].view(B, -1, 64).permute(0, 2, 1)

        angle_features = self.conv_angle(angle_features)
        depth_features = self.conv_depth(depth_features)
        width_features = self.conv_width(width_features)
        score_features = self.conv_score(score_features)

        # split prediction
        end_points['grasp_angle_pred'] = angle_features  # [B, 12, num_points]
        end_points['grasp_depth_pred'] = depth_features  # [B, 4, num_points]
        end_points['grasp_score_pred'] = score_features  # [B, 1, num_points]
        end_points['grasp_width_pred'] = width_features  # [B, 6, num_points]
        return end_points


class MultiHeadAttn(nn.Module):
    def __init__(self, dim, nhead, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.nhead = nhead
        self.head_dim = int(dim // nhead)
        assert self.nhead * self.head_dim == self.dim
        self.linears = nn.ModuleList([nn.Linear(dim, dim) for _ in range(4)])
        if dropout == 0:
            self.dropout = None
        else:
            self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(queries, keys, values, mask=None, dropout=None):
        """
            queries: B x H x S x headdim
            keys: B x H x L x headdim
            values: B x H x L x headdim
            mask: B x 1 x S x L
        """
        head_dim = queries.size(-1)
        scores = queries @ keys.transpose(-1, -2) / math.sqrt(head_dim)  # B x H x S x L
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        scores = torch.softmax(scores, dim=-1)
        if dropout is not None:
            scores = dropout(scores)
        return scores @ values  # B x H x S x head_dim

    def forward(self, query, key, value, mask=None):
        """  (bs, len, feat_dim)
            query: B x S x D
            key: B x L x D
            value: B x L x D
            mask: B x S x L
        """
        batch_size = query.size(0)
        if mask is not None:
            mask = mask.unsqueeze(1)  # B x 1 x S x L, 1 for heads
        queries, keys, values = [
            layer(x).view(batch_size, -1, self.nhead, self.head_dim).transpose(1, 2)
            for layer, x in zip(self.linears[:3], (query, key, value))
        ]  # (bs, nhead, max_len, head_dim) for word feat
        result = self.attention(queries, keys, values, mask, self.dropout)  # (bs, nhead, max_len, head_dim)
        result = result.transpose(1, 2).contiguous().view(batch_size, -1, self.dim)  # (bs, max_len, dim)

        return self.linears[-1](result)


class AttentionModule(nn.Module):
    def __init__(self, dim, n_head, msa_dropout):
        super().__init__()
        self.dim = dim
        self.msa = MultiHeadAttn(dim, n_head, dropout=msa_dropout)
        self.norm1 = nn.LayerNorm(dim)

    def forward(self, q, k, v, mask):
        msa = self.msa(q, k, v, mask)
        x = self.norm1(v + msa)

        return x

