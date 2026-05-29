import torch
import os
import numpy as np

def kmeans_pp_pytorch(features, cluster_num=10, save_dir="./kmeans_result", max_iter=100, device='cuda'):
    os.makedirs(save_dir, exist_ok=True)

    # 转为 tensor
    features = torch.tensor(features, dtype=torch.float32).to(device)
    N, D = features.shape

    # ----- KMeans++ 初始化 -----
    centers = []
    # 1. 随机选择第一个中心
    idx = torch.randint(0, N, (1,), device=device)
    centers.append(features[idx])
    for _ in range(1, cluster_num):
        # 计算所有点到当前中心的最小距离
        dists = torch.stack([torch.cdist(features, c) for c in centers], dim=0)  # [k, N, 1]
        min_dists = torch.min(dists, dim=0)[0].squeeze()  # [N]
        probs = min_dists ** 2
        probs /= probs.sum()
        new_idx = torch.multinomial(probs, 1)
        centers.append(features[new_idx])

    centers = torch.cat(centers, dim=0)  # [cluster_num, D]

    # ----- KMeans 聚类 -----
    for _ in range(max_iter):
        # 分配每个点到最近中心
        dists = torch.cdist(features, centers)  # [N, cluster_num]
        labels = torch.argmin(dists, dim=1)  # [N]
        # 计算新的中心
        new_centers = torch.zeros_like(centers)
        for k in range(cluster_num):
            mask = (labels == k)
            if mask.any():
                new_centers[k] = features[mask].mean(dim=0)
            else:  # 防止空簇
                new_centers[k] = features[torch.randint(0, N, (1,))]

        if torch.allclose(centers, new_centers, atol=1e-4):
            break
        centers = new_centers
    # ----- 保存结果 -----
    np.save(os.path.join(save_dir, f"centers_{cluster_num}.npy"), centers.cpu().numpy())
    np.save(os.path.join(save_dir, f"labels_{cluster_num}.npy"), labels.cpu().numpy())
    print(f"KMeans++ clustering complete. Results saved to: {save_dir}")

if __name__ == "__main__":
    feature = np.load('/raid/tianwz/Graspness/pretrain/logs/z_dict/kmeans_output/64_zdict.npy')
    kmeans_pp_pytorch(features=feature,cluster_num=64,save_dir="/raid/tianwz/Graspness/pretrain/logs/z_dict/kmeans_output",max_iter=100,device="cuda" if torch.cuda.is_available() else "cpu")
