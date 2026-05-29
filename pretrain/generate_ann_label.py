import numpy as np

# 总长度
total_len = 255

# 单个模式
pattern = [0]*5 + [1]*5 + [2]*5 + [2]*5 + [1]*5 + [0]*5  # 长度30

# 每组长度
group_len = 30

# 需要几组
num_full_groups = total_len // group_len  # 8
remaining = total_len % group_len         # 16

# 用 pattern 重复
full_pattern = pattern * num_full_groups

# 加上最后一组
final_pattern =[1] + full_pattern + pattern[:remaining]

# 转成 numpy 数组
ann = np.array(final_pattern)
np.save('/raid/tianwz/class.npy', ann)
print(ann)
print(f"Length: {len(ann)}")
