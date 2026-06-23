import argparse
import sys

def str2bool(v):
    if isinstance(v, bool):
       return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def decoder_name(d):
    if d.lower() == 'distmult':
        return 'DistMult'
    if d.lower() == 'transe':
        return 'TransE'
    if d.lower() == 'rotate':
        return 'RotatE'


parser = argparse.ArgumentParser(allow_abbrev=False)

# Encoder 
parser.add_argument('--num_layers', default=2, type=int, help='number of convolution layers')
parser.add_argument('--emb_dim', default=200, type=int, help='embedding dimension of entity & relations')
parser.add_argument('--block_dim', default=5, type=int, help='dimension of blocks used in block decomposition')
parser.add_argument('--num_bases', default=0, type=int, help='number of bases for RGCN')
parser.add_argument('--activ_func', default='relu', type=str, help='activation function')
parser.add_argument('--neg_slope', default=0.01, type=float, help='negative slope for leaky relu')
parser.add_argument('--gcn', default='fastrgcn', type=str, help='type of GCN to use')
parser.add_argument('--normalize_embeddings', default=False, type=str2bool, help='whether to normalize embeddings')
parser.add_argument('--normalize_by_numrel', default=False, type=str2bool, help='whether to normalize embeddings by number of relations')
parser.add_argument('--use_selective_embeddings', default=False, type=str2bool, help='whether to selectively choose between raw embeddings and RGCN embeddings')
parser.add_argument('--freeze_raw_entities', default=False, type=str2bool, help='freeze raw entities')
parser.add_argument('--sep_rel_emb_dim', default=False, type=str2bool, help='whether to use separate embedding dimensions for relation embeddings')
parser.add_argument('--sensitivity', default=0, type=float, help='sensitivity for ratio between raw and rgcn embeddings')
parser.add_argument('--use_prototype', default=False, type=str2bool, help='whether to use prototype embeddings')
parser.add_argument('--prototype_loss_weight', default=0.1, type=float, help='weight for prototype loss')
parser.add_argument('--use_anchor', default=True, type=str2bool, help='whether to use graph-independent anchor')
parser.add_argument('--use_anchor_after0', default=False, type=str2bool, help='whether to use anchor after snapshot 0')
parser.add_argument('--anchor_weight', default=0.5, type=float, help='weight for anchor embeddings')
parser.add_argument('--anchor_weight_ada', default=False, type=str2bool, help='whether to use adaptive weight for anchor embeddings based on node degree')
parser.add_argument('--degree_high_threshold', default=50, type=int, help='threshold for defining high degree entities')
parser.add_argument('--degree_low_threshold', default=10, type=int, help='threshold for defining low degree entities')

# GCN
parser.add_argument('--hid_dim', default=200, type=int, help='embedding dimension of hidden representation')
parser.add_argument('--self_loop', default=False, type=str2bool, help='whether to use self-loop')
parser.add_argument('--aggregation', default='mean', type=str, help='aggregation method for RGCN', choices=['mean', 'add', 'max'])

# Encoder regularization
parser.add_argument('--dropout_general', default=0.2, type=float, help='dropout rate for general edges')
parser.add_argument('--dropout_selfloop', default=0.2, type=float, help='dropout rate for self-loop edges')
parser.add_argument('--reg_mag', default=False, type=str2bool, help='whether to use magnitude regularization')
parser.add_argument('--reg_mag_weight', default=1.0, type=float, help='weight for magnitude regularization')
parser.add_argument('--default_reg', default=True, type=str2bool, help='whether to use default l2 regularization')
parser.add_argument('--no_reg_for_old_emb', default=False, type=str2bool, help='whether to not use regularization for old embeddings')
parser.add_argument('--no_reg_for_rel', default=False, type=str2bool, help='whether to not use regularization for relation embeddings')
parser.add_argument('--local_sampling', default=False, type=str2bool, help='whether to use local sampling for edge info')
parser.add_argument('--local_sample_size', default=20, type=int, help='number of neighbors to sample for local sampling')
parser.add_argument('--reg_rgcn_weight', default=False, type=str2bool, help='whether to use l2 regularization for RGCNConv weight')

# Decoder regularization 
parser.add_argument('--decoder', default='distmult', type=decoder_name, help='decoder name')
parser.add_argument('--penalty', default=0.01, type=float, help='penalty for l2')
parser.add_argument('--use_cos', default=False, type=str2bool, help='use cosine similarity for decoder')
parser.add_argument('--concat_rel_emb', default=False, type=str2bool, help='use concatenated relation embeddings')
parser.add_argument('--loss_func', default='bce', type=str, help='loss function', choices=['margin', 'bce', 'masked_bce', 'infonce', 'focal', 'adversarial_bce'])
parser.add_argument('--adversarial_temperature', default=1.0, type=float, help='temperature for self-adversarial negative sampling weight in adversarial_bce loss')
parser.add_argument('--focal_gamma', default=2.0, type=float, help='gamma for focal loss')
parser.add_argument('--threshold_score', default=0.0, type=float, help='threshold for masked bce')
parser.add_argument('--info_nce_temperature', default=1.0, type=float, help='temperature for info nce loss')

# TransE
parser.add_argument('--margin', default=8.0, type=float, help='the margin of MarginLoss used for TransE')

# Optimizer 
parser.add_argument('--optimizer_name', default='Adam', help='optimizer to use')
parser.add_argument('--lr', default=0.01, type=float, help='learning rate')

# Training 
parser.add_argument('--neg_ratio', default=1, type=int, help='how many negative samples to create per positive sample')
parser.add_argument('--neg_relation', default=False, type=str2bool, help='generate negative relation samples')
parser.add_argument('--neg_from_curr', default=False, help='whether to sample negative samples from only current snapshot entities')
parser.add_argument('--neg_from_present_prev', default=False, help="whether to sample negative samples excluding the ones that appeared earlier but doesn't appear currently")
parser.add_argument('--filtered', default=True, type=bool, help='generate negative samples in filtered setting or not')
parser.add_argument('--epoch_num', default=10000, type=int, help='maximum number of epochs for training')
parser.add_argument('--evaluate_every', default=10, type=int, help='check validation for every specified epochs')
parser.add_argument('--patience', default=5, type=int, help='patience for early stopping')
parser.add_argument('--batch_size', default=512, type=int, help='batch size')
parser.add_argument('--x_rel_sim', default=False, type=str2bool, help='whether to use x & rel cosine similarity loss for training')
parser.add_argument('--raw_x_sim', default=False, type=str2bool, help='whether to use cosine similarity loss between raw entity embeddings & RGCN entity embeddings for training')
parser.add_argument('--use_accumulated_train', default=False, type=str2bool, help='use accumulated training data')
parser.add_argument('--use_grad_scale', default=False, type=str2bool, help='use gradient scaling for old entities')
parser.add_argument('--train_ent_rel_cor', default=False, type=str2bool, help='train entity & relation correlation')
parser.add_argument('--build_edge_at_train', default=False, type=str2bool, help='build edge at train time')
parser.add_argument('--build_edge_per_batch', default=False, type=str2bool, help='whether to build edge per batch')

parser.add_argument('--use_rgcn_traindataset', default=False, type=str2bool, help='whether to use RGCNTrainDataset or not')
parser.add_argument('--train_batch_size', default=4096, type=int, help='training batch size')

parser.add_argument('--triple_weight', default=False, type=str2bool, help='whether to use triple weights for training')
parser.add_argument('--norm_grad', default=1.0, type=float, help='weight for gradient scaling')

# Graph 
parser.add_argument('--bidirectional', default=True, type=str2bool, help='add inverse edges in order to make the graph bidirectional')
parser.add_argument('--split_ratio', default=0.5, type=float, help='ratio of sampling train data graph')
parser.add_argument('--inverse', default=True, type=str2bool, help='add inverse edges')
parser.add_argument('--use_accumulated', default=False, type=str2bool, help='use accumulated graph for GCN')
parser.add_argument('--virtual_master', default=False, type=str2bool, help='whether to use a virtual master node for GCN')
parser.add_argument('--keep_master_edge', default=False, type=str2bool, help='whether to keep the edge with master entity during edge sampling')
parser.add_argument('--master_num', default=1, type=int, help='number of mastern nodes')
parser.add_argument('--master_train', default=False, type=str2bool, help='whether to use master node as training data')
parser.add_argument('--virtual_edge', default=False, type=str2bool, help='whether to use virtual edge')
parser.add_argument('--virtual_edge_per_epoch', default=False, type=str2bool, help='whether to build virtual edges per epoch')
parser.add_argument('--virtual_edge_split_ratio', default=1.0, type=float, help='ratio of virtual edges to sample')

# Continual Learning
parser.add_argument('--snapshot_num', default=5, type=int, help='number of snapshots')
parser.add_argument('--snapshot', default=0, type=int, help='current snapshot')
parser.add_argument('--snapshot_test', default=0, type=int, help='current snapshot')
parser.add_argument('--snapshot_start', default=0, type=int, help='starting snapshot for training')
parser.add_argument('--cl', default="", type=str, help='which Continual learning method to use', choices=['replay', 'replay_ewc', 'local_aug', 'ewc', 'memory_replay', 'distill', 'role', 'cuber'])
parser.add_argument('--train_from_scratch', default=False, type=str2bool, help='train from scratch')
parser.add_argument('--transfer_x_to_ent', default=True, type=str2bool, help='transfer x to entity embeddings')

# Continual Learning (GMR)
parser.add_argument('--simple', default=True, type=str2bool, help="whether to use the simple version of Graph Memory Replay")
parser.add_argument('--only_provide', default=True, type=str2bool, help="whether the cluster has bidirectional connection with the node during convolution")
parser.add_argument('--cluster_num', default=100, type=int, help='number of clusters to be created during reduce')

# Continual Learning (EWC)
parser.add_argument('--regular_weight', default=10, type=float, help='Regularization strength: alpha')
parser.add_argument('--only_embedding', default=False, type=str2bool, help='whether to use EWC only for embedding')

# Continual Learning (Replay)
parser.add_argument('--use_memory_replay', default=False, type=str2bool, help='whether to use replay')
parser.add_argument('--replay_size', default=1000, type=int, help='number of samples to be replayed')
parser.add_argument('--store_memory', default="random", type=str, help='how to store memory samples', choices=['random', 'priority_high', 'priority_low', 'uniform'])
parser.add_argument('--use_for_conv', default=False, type=str2bool, help='whether to use memory samples for convolution')

# Continual Learning (Distillation)
parser.add_argument('--distill_losses', default=[], nargs='+', help='List of distillation losses and weights in format name:weight')
parser.add_argument('--old_param_grad_scale', default=0.0, type=float, help='Scale of the gradient from original loss for old parameters (0.0=No Original Loss on Old Params)')
parser.add_argument('--use_freeze_epoch', default=False, type=str2bool, help='whether to use freeze epoch for distillation')
parser.add_argument('--freeze_epoch', default=200, type=int, help='number of epochs to freeze the embeddings of old entities & relations')
parser.add_argument('--use_ema', default=False, type=str2bool, help='whether to use exponential moving average for distillation')
parser.add_argument('--ema', default=0.999, type=float, help='exponential moving average for distillation')
parser.add_argument('--ema_start', default=0, type=int, help='number of epochs to start exponential moving average for distillation')
parser.add_argument('--use_mask_distill', default=False, type=str2bool, help='whether to use mask distillation loss for distillation')
parser.add_argument('--use_residual', default=False, type=str2bool, help='whether to use residual connection for distillation')
parser.add_argument('--cossim_kl_temperature', default=0.1, type=float, help='temperature for cossim_kl loss')
parser.add_argument('--center_cka', default=True, type=str2bool, help='whether to use centered kernel alignment for distillation')

# Logit distillation 
parser.add_argument('--temperature', default=1, type=float, help='temperature for softmax')
parser.add_argument('--logit_top_k', default=0, type=int, help='top k for logit distillation')
parser.add_argument('--prev_train_logit', default=False, type=str2bool, help='use previous snapshot train data for logit distillation')
parser.add_argument('--unique', default=False, type=str2bool, help='whether to use unique head & rel pair for logit distillation')
parser.add_argument('--uniform_sample', default=False, type=str2bool, help='whether to use training data with uniform samples from each previous snapshot')
parser.add_argument('--uniform_size', default=10000, type=int, help='number of unique samples per snapshot')
parser.add_argument('--use_custom_data', default=False, type=str2bool, help='whether to use custom data for distillation')
parser.add_argument('--std_logit', default=False, type=str2bool, help='whether to use standardized logit for distillation')
parser.add_argument('--ortho_grad', default=False, type=str2bool, help='whether to use Gradient Projection for corrupted entities in negative samples')
parser.add_argument('--save_logit_data', default=False, type=str2bool, help='whether to save logit distillation data or not')
parser.add_argument('--filter_train_logit', default=False, type=str2bool, help='whether to filter only positive samples (strip negatives) from the training batch for logit distillation')
parser.add_argument('--dynamic_distill', default=False, type=str2bool, help='whether to use dynamic logit distillation')
parser.add_argument('--matching_old_new', default='', type=str, help='how to match the logit scores of old and new entities for logit distillation', choices=['mmd', 'moment'])
parser.add_argument('--sep_logit', default=False, type=str2bool, help='whether to use separated logit distillation')
parser.add_argument('--norm_logit', default=False, type=str2bool, help='whether to use normalized logits')
parser.add_argument('--cossim_logit', default=False, type=str2bool, help='whether to use cosine similarity loss for logit distillation')
parser.add_argument('--alpha', default=1.0, type=float, help='distillation weight for inter class logit distillation')
parser.add_argument('--beta', default=1.0, type=float, help='distillation weight for intra class logit distillation')
parser.add_argument('--use_threshold_logit', default=False, type=str2bool, help='whether to use threshold logit')
parser.add_argument('--threshold_logit', default=0.0, type=float, help='threshold value for logit values to be included in logit distillation loss')

# Augmented Logit distillation
parser.add_argument('--augment_train_logit', default='', type=str, help='use augmented train data for logit distillation', choices=['pseudo', 'confidence', 'logit', 'query_energy', 'relation_aug', 'conf_logit', 'conf_logit_per_snapshot'])
parser.add_argument('--augment_ratio', default=0.5, type=float, help='ratio of augmented data to be used for logit distillation')
parser.add_argument('--augment_num', default=10000, type=int, help='number of samples to be used for logit distillation')
parser.add_argument('--augment_fixed', default=False, type=str2bool, help='whether to use fixed augmented data for logit distillation')
parser.add_argument('--augment_threshold_conf', default=0.001, type=float, help='threshold for confidence-based augmentation')
parser.add_argument('--augment_threshold_logit', default=0, type=float, help='threshold for logit-based augmentation')
parser.add_argument('--augment_ada_threshold', default=False, type=str2bool, help='whether to use adaptive threshold for confidence-based augmentation')
# parser.add_argument('--augment_threshold_auto', default=False, types=str2bool, help='whether to automatically determine the threshold for confidence-based augmentation')
parser.add_argument('--augment_batch_size', default=1024, type=int, help='batch size for augmented data')
parser.add_argument('--augment_method', default=1, type=int, help='method for building augmented facts: 1 for method1, 2 for method2')
parser.add_argument('--train_with_pseudo_triple', default=False, type=str2bool, help='whether to use pseudo triples for training')
parser.add_argument('--pseudo_triple_num', default=1000, type=int, help='number of pseudo triples to use for training')
parser.add_argument('--pseudo_top_k', default=10, type=int, help='top k while selecting pseudo triples')
parser.add_argument('--force_coverage', default=False, type=str2bool, help='whether to force coverage of entities')
parser.add_argument('--target_coverage_ent', default=5, type=int, help='target coverage of entities')
parser.add_argument('--target_coverage_rel', default=5, type=int, help='target coverage of relations')
parser.add_argument('--max_iter', default=1000, type=int, help='max iteration for force coverage')
parser.add_argument('--filter_logit_data', default=False, type=str2bool, help='whether to filter out augmented logit distillation data according to the current training data')

parser.add_argument('--reverse_kl', default=False, type=str2bool, help='whether to use reverse KL divergence for logit distillation')

# Decoupled Knowledge Distillation 
parser.add_argument('--decoupled', default=False, type=str2bool, help='whether to use decoupled knowledge distillation')
parser.add_argument('--binary_decoupled', default=True, type=str2bool, help='whether to use binary decoupled knowledge distillation')
parser.add_argument('--filter_logit_data', default=False, type=str2bool, help='whether to filter out augmented logit distillation data according to the current training data')
parser.add_argument('--decoupled_target', default=1.0, type=float, help='weight for target distribution of decoupled knowledge distillation')
parser.add_argument('--decoupled_nontarget', default=1.0, type=float, help='weight for non-target distribution of decoupled knowledge distillation')
# parser.add_argument('--decoupled_temperature', default=1.0, type=float, help='temperature for decoupled knowledge distillation')
parser.add_argument('--temperature_target', default=1, type=float, help='temperature for softmax of target')
parser.add_argument('--temperature_non_target', default=1, type=float, help='temperature for softmax of non-target')

# Continual Learning (CUBER)
parser.add_argument('--epsilon1', default=0.5, type=float, help='CUBER: threshold for sufficient projection')
parser.add_argument('--epsilon2', default=0.0, type=float, help='CUBER: threshold for positive correlation')
parser.add_argument('--lambda_cuber', default=1.0, type=float, help='CUBER: regularization strength')
parser.add_argument('--beta_cuber', default=0.01, type=float, help='CUBER: learning rate for Q matrix')
parser.add_argument('--num_singular', default=20, type=int, help='CUBER: number of singular values to keep for bases')

# Augmentation (VAE)
parser.add_argument('--pretrain_lr', default=1e-5, type=float, help='learning rate for pretraining CVAE')
parser.add_argument('--pretrain_batch_size', default=8192, type=int, help='batch size for pretraining CVAE')
parser.add_argument('--conditional', default=True, type=str2bool, help='whether to use CVAE or VAE')
parser.add_argument('--latent_size', default=10, type=int, help='size of latent representation of VAE')
parser.add_argument('--total_iterations', default=10000, type=int, help='size of latent representation of VAE')
parser.add_argument('--sample_num', default=2, type=int, help='number of samples to be generated during training')

# General 
parser.add_argument('--gpu', default=0, type=int, help='select which gpu to use')
parser.add_argument('--dataset', default='ENTITY', type=str, help='dataset name')
parser.add_argument('--log_path', default='/NAS/seungwon/MyRGCN_CL/output/logs', type=str, help='path of directory where the logs will be saved at')
parser.add_argument('--save_path', default='/NAS/seungwon/MyRGCN_CL/output/best_models', type=str, help='path of directory where best models will be saved at')
parser.add_argument('--trial', default=0, type=int, help='trial number to identify model')
parser.add_argument('--use_process_epoch_test', default=False, type=str2bool, help='use use_process_epoch_test() for model_process')

parser.add_argument('--test', default=False, type=str2bool, help='test purpose')
parser.add_argument('--save_neg_sampling_info', default=False, type=str2bool, help='whether to save negative sample information')

args, _ = parser.parse_known_args()