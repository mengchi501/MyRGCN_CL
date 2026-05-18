import os
import pickle
import torch
import numpy as np

from src.data_load.KnowledgeGraph import KnowledgeGraph
from src.utils import build_facts
from src.parse_args import args

def main():
    data_path = '/NAS/seungwon/CKGE_dataset'
    args.dataset = 'ENTITY'
    args.data_path = os.path.join(data_path, args.dataset)
    args.gpu = 2
    args.emb_dim = 200
    args.hid_dim = 200
    args.snapshot = 0
    args.valid = False
    args.test_FWT = False
    args.snapshot_test = 0
    args.cl = 'distill'
    args.use_accumulated = False
    args.use_anchor = True
    args.transfer_x_to_ent = True
    args.self_loop = False
    args.augment_ratio = 1.0
    
    args.transfer = True

    torch.cuda.set_device(int(args.gpu))
    _ = torch.tensor([1]).cuda()
    args.device = _.device

    # Initialize Knowledge Graph and load all required snapshots
    kg = KnowledgeGraph(args)
    for i in range(args.snapshot_num):
        if i > 0:
            kg.load_data(i)

    num_per_snapshot = 5000
    # Set up saving directory
    save_dir = f'/NAS/seungwon/MyRGCN_CL/pickle_files/logit_train_data/size_{num_per_snapshot}'
    os.makedirs(save_dir, exist_ok=True)

    for i in range(1, args.snapshot_num):
        # We need an equal ratio from each previous snapshot
        sampled_data_list = []
        
        print(f"Processing Snapshot {i}: sampling {num_per_snapshot} from {i} previous snapshots.")
        if args.transfer:
            if i > 1:
                with open(os.path.join(save_dir, f'snapshot_{i-1}_transfer.pkl'), 'rb') as f:
                    prev_sampled_data = pickle.load(f)
                sampled_data_list.append(prev_sampled_data)
            prev_train_data = build_facts(kg.snapshots[i-1].train_new)[:, :2]
            prev_unique = torch.unique(prev_train_data, dim=0)
            
            num_available = len(prev_unique)
            num_to_sample = min(num_per_snapshot, num_available)
            
            # Randomly sample unique facts
            indices = torch.randperm(num_available)[:num_to_sample]
            sampled_unique = prev_unique[indices]
            
            sampled_data_list.append(sampled_unique)
        else:
            for j in range(i):
                # Extract previous train data and find unique facts (head, relation)
                prev_train_data = build_facts(kg.snapshots[j].train_new)[:, :2]
                prev_unique = torch.unique(prev_train_data, dim=0)
                
                num_available = len(prev_unique)
                num_to_sample = min(num_per_snapshot, num_available)
                
                # Randomly sample unique facts
                indices = torch.randperm(num_available)[:num_to_sample]
                sampled_unique = prev_unique[indices]
                
                sampled_data_list.append(sampled_unique)
            
        # Aggregate samples from all previous snapshots
        aggregated_data = torch.cat(sampled_data_list, dim=0)
        
        # Leave only the unique samples across all previous snapshots combined
        final_data = torch.unique(aggregated_data, dim=0)
        
        # Save to picke file format
        if args.transfer:
            save_path = os.path.join(save_dir, f'snapshot_{i}_transfer.pkl')
        else:
            save_path = os.path.join(save_dir, f'snapshot_{i}.pkl')
        with open(save_path, 'wb') as f:
            pickle.dump(final_data, f)
            
        print(f"Snapshot {i}: Saved {len(final_data)} unique samples to {save_path}\n")

if __name__ == '__main__':
    main()
