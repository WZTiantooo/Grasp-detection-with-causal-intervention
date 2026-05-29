import argparse
import os
parser = argparse.ArgumentParser()

# data relevant
parser.add_argument('--dataset_root', default='/raid/wlc/graspnet', help='Dataset root')
parser.add_argument('--camera', default='kinect', help='Camera split [realsense/kinect]')
parser.add_argument('--seed_feature_dim', type=int, default=512, help='the dimension of the seed feature')
# log
parser.add_argument('--log_dir', default='logs/kinect4', help='Dump dir to save model checkpoint [default: log]')

# model setting
parser.add_argument('--model', type=str, default='graspness', help='graspnessp')
parser.add_argument('--num_point', type=int, default=20000, help='Point number [default: 20000]')

# graspness setting
parser.add_argument('--grasp_max_width', type=float, default=0.1, help='The max width of the grasp [default: 0.1]')
parser.add_argument('--graspness_threshold', type=float, default=0.1,
                    help='Threshold of the graspness [default: 0.1], less than the threshold is unacceptable')
parser.add_argument('--num_view', type=int, default=300, help='Loss weight of the objectness term')
parser.add_argument('--num_angle', type=int, default=12, help='Loss weight of the objectness term')
parser.add_argument('--num_depth', type=int, default=4, help='Loss weight of the objectness term')
parser.add_argument('--m_point', type=int, default=1024, help='Point number after graspness [default: 1024]')

#causal intervention setting
parser.add_argument('--hidden_size', type=int, default=768, help="Hidden size")
parser.add_argument('--feature_dim', type=int, default=256, help='the dimension of the seed feature')
parser.add_argument('--dict_feature_dim', type=int, default=512, help='the dimension of the seed feature')
parser.add_argument('--layer_norm_eps', type=float, default=1e-8, help="Layer normalization epsilon")
parser.add_argument('--hidden_dropout_prob', type=float, default=0.1, help="Hidden dropout probability")
parser.add_argument('--num_attention_heads', type=int, default=12, help="Number of attention heads")
parser.add_argument('--attention_probs_dropout_prob', type=float, default=0.1, help="Attention probs dropout probability")
parser.add_argument('--is_decoder', type=bool, default=False, help="the bool of Is decoder")
parser.add_argument('--do_add_method', default='door', help="[add , door , concat]")
parser.add_argument('--do_back_type', default='type_2', help="[type_1,type_2]")
parser.add_argument('--with_zp', type=bool,default=False,help="use latent probability or no")#运行脚本时带--with_zp表示使用先验概率，默认不使用,第14次训练时开始用此参数
parser.add_argument('--more_linear', type=bool,default=False,help="use more linear or no")
parser.add_argument('--more_newlinear', type=bool,default=False,help="use more linear or no")
parser.add_argument('--more_bn', type=bool,default=False,help="use more linear or no")
parser.add_argument('--without_attention', type=bool,default=False,help="use attention or no")#默认是False
parser.add_argument('--zdict_size',type=int,default=64)
parser.add_argument('--short_cut', type=bool,default=True,help="use attention or no")
# loss setting
parser.add_argument('--objectness_loss_weight', type=float, default=1, help='Loss weight of the objectness term')
parser.add_argument('--graspness_loss_weight', type=float, default=10, help='Loss weight of the graspness term')
parser.add_argument('--view_loss_weight', type=float, default=100, help='Loss weight of the view term')
parser.add_argument('--angle_loss_weight', type=float, default=1, help='Loss weight of the angle term')
parser.add_argument('--depth_loss_weight', type=float, default=1, help='Loss weight of the depth term')
parser.add_argument('--score_loss_weight', type=float, default=1, help='Loss weight of the score term')
parser.add_argument('--width_loss_weight', type=float, default=10, help='Loss weight of the width term')

# training setting
parser.add_argument('--checkpoint_path', default='logs/kinect4/checkpoint.tar', help='Model checkpoint')#'/raid/tianwz/ECCV/BestCausal/rebuttallogs/realsense4/graspnesscheckpoint.tar'
parser.add_argument('--resume', action='store_true', help='Whether to resume from checkpoint')
parser.add_argument('--max_epoch', type=int, default=11, help='Epoch to run [default: 18]')
parser.add_argument('--batch_size', type=int, default=4, help='Batch Size during training [default: 2]')
parser.add_argument('--learning_rate', type=float, default=0.001, help='Initial learning rate [default: 0.001]')
parser.add_argument('--weight_decay', type=float, default=0, help='Optimization L2 weight decay [default: 0]')
parser.add_argument('--voxel_size', type=float, default=0.005, help='Voxel size (in metters)')

# testing setting
parser.add_argument('--save_dir', type=str, help='Dir to save outputs')
parser.add_argument('--test_mode', type=str, help='Mode of the testing (seen, similar, novel)')
parser.add_argument('--collision_thresh', type=float, default=0,
                    help='Collision threshold in collision detection [default: 0], if used, set to 0.01')
parser.add_argument('--inference', action='store_true', help='Whether to inference')

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
cfgs = parser.parse_args()
