import torch.nn as nn
import torch


def get_loss(end_points):
    objectness_loss, end_points = compute_objectness_loss(end_points)
    graspness_loss, end_points = compute_graspness_loss(end_points)
    scene_loss, end_points = compute_scene_loss(end_points)
    ann_loss, end_points = compute_ann_loss(end_points)
    loss = objectness_loss + 10 * graspness_loss + scene_loss +ann_loss
    end_points['loss/overall_loss'] = loss
    return loss, end_points

def compute_scene_loss(end_points):
    criterion = nn.CrossEntropyLoss(reduction='mean')
    scene_pred = end_points['scene_pred']  # (B, num_classes)
    scene_label = end_points['scene']      # (B, )
    # 如果scene_label不是从0开始的，减去1
    if scene_label.min() > 0:
        scene_label = scene_label - 1

    loss = criterion(scene_pred, scene_label.long())
    end_points['loss/scene_loss'] = loss

    # 计算准确率
    scene_pred_class = torch.argmax(scene_pred, dim=1)  # (B,)

    # 总体准确率
    end_points['scene_acc'] = (scene_pred_class == scene_label.long()).float().mean()

    return loss, end_points

def compute_ann_loss(end_points):
    criterion = nn.CrossEntropyLoss(reduction='mean')
    ann_pred = end_points['ann_pred']  # (B, num_classes)
    ann_label = end_points['ann']      # (B, )
    num_classes = ann_pred.shape[1]
    if ann_label.min() > 0:
        ann_label = ann_label - 1
        
    assert ann_label.min() >= 0, f"Label min < 0: {ann_label.min()}"
    assert ann_label.max() < num_classes, f"Label max >= num_classes: {ann_label.max()} vs {num_classes}"

    loss = criterion(ann_pred, ann_label.long())
    end_points['loss/ann_loss'] = loss

    # 计算准确率
    ann_pred_class = torch.argmax(ann_pred, dim=1)  # (B,)

    # 总体准确率
    end_points['ann_acc'] = (ann_pred_class == ann_label.long()).float().mean()

    return loss, end_points

def compute_objectness_loss(end_points):
    criterion = nn.CrossEntropyLoss(reduction='mean')
    objectness_score = end_points['objectness_score']
    objectness_label = end_points['objectness_label']
     
    loss = criterion(objectness_score, objectness_label)
    end_points['loss/stage1_objectness_loss'] = loss

    objectness_pred = torch.argmax(objectness_score, 1)
    end_points['stage1_objectness_acc'] = (objectness_pred == objectness_label.long()).float().mean()
    end_points['stage1_objectness_prec'] = (objectness_pred == objectness_label.long())[
        objectness_pred == 1].float().mean()
    end_points['stage1_objectness_recall'] = (objectness_pred == objectness_label.long())[
        objectness_label == 1].float().mean()
    return loss, end_points


def compute_graspness_loss(end_points):
    criterion = nn.SmoothL1Loss(reduction='none')
    graspness_score = end_points['graspness_score'].squeeze(1)
    graspness_label = end_points['graspness_label'].squeeze(-1)
    loss_mask = end_points['objectness_label'].bool()
    loss = criterion(graspness_score, graspness_label)
    loss = loss[loss_mask]
    loss = loss.mean()
    
    graspness_score_c = graspness_score.detach().clone()[loss_mask]
    graspness_label_c = graspness_label.detach().clone()[loss_mask]
    graspness_score_c = torch.clamp(graspness_score_c, 0., 0.99)
    graspness_label_c = torch.clamp(graspness_label_c, 0., 0.99)
    rank_error = (torch.abs(torch.trunc(graspness_score_c * 20) - torch.trunc(graspness_label_c * 20)) / 20.).mean()
    end_points['stage1_graspness_acc_rank_error'] = rank_error

    end_points['loss/stage1_graspness_loss'] = loss
    return loss, end_points
