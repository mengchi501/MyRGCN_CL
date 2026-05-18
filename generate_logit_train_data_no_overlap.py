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
    args.gpu = 0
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
    
    args.transfer = False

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

    # Global set to keep track of all previously used (head, relation) 
    # pairs across all snapshots to ensure absolutely zero overlap 
    # between any two generated logit distillation datasets.
    used_pairs = set()

    for i in range(1, args.snapshot_num):
        sampled_data_list = []
        
        print(f"Processing Snapshot {i}: sampling {num_per_snapshot} from {i} previous snapshots.")
        
        for j in range(i):
            # Extract previous train data and find unique facts (head, relation)
            prev_train_data = build_facts(kg.snapshots[j].train_new)[:, :2]
            prev_unique = torch.unique(prev_train_data, dim=0)
            
            # Convert to list of tuples for iteration
            prev_unique_list = [tuple(x) for x in prev_unique.cpu().tolist()]
            
            # Filter out pairs that have already been sampled in previous logit data files
            available_pairs_list = [pair for pair in prev_unique_list if pair not in used_pairs]
            
            num_available = len(available_pairs_list)
            num_to_sample = min(num_per_snapshot, num_available)
            
            if num_to_sample > 0:
                # Randomly sample from the mutually-exclusive available pairs
                indices = torch.randperm(num_available)[:num_to_sample].tolist()
                
                sampled_tuples = [available_pairs_list[idx] for idx in indices]
                sampled_unique = torch.tensor(sampled_tuples, dtype=torch.long)
                sampled_data_list.append(sampled_unique)
                
                # Add newly sampled pairs to the used_pairs set to forbid future overlap
                for pair in sampled_tuples:
                    used_pairs.add(pair)
            
            print(f"\tSource Snapshot {j}: Sampled {num_to_sample} / {num_available} available (out of {len(prev_unique)} original unique pairs).")
            
        # Aggregate samples from all previous snapshots
        if sampled_data_list:
            aggregated_data = torch.cat(sampled_data_list, dim=0)
            
            # Keep unique samples across all previous snapshots combined
            final_data = torch.unique(aggregated_data, dim=0).to(args.gpu)
            
            # Save to pickle file
            save_path = os.path.join(save_dir, f'snapshot_{i}.pkl')
            with open(save_path, 'wb') as f:
                pickle.dump(final_data, f)
                
            print(f"Snapshot {i}: Saved {len(final_data)} unique samples to {save_path}\n")
        else:
            print(f"Snapshot {i}: No data available to sample.\n")

if __name__ == '__main__':
    main()
