
import torch
import torch.nn as nn
import numpy as np
import os
import sys
import pickle
from datetime import datetime
from src.parse_args import args
from main import Hub
from torch.utils.data import DataLoader
from src.data_load.data_loader import TestDataset

def save_per_entity_rank():
    # Force specific args
    args.dataset = 'ENTITY'
    args.gcn = 'fastrgcn' # Specified in cka_distill.out
    # args.decoder = 'DistMult'
    args.decoder = 'TransE'
    args.cl = 'distill' # Needed for DistillRGCN
    args.emb_dim = 200
    args.hid_dim = 200
    args.num_layers = 2
    args.batch_size = 512

    args.valid = False # Needed for TestDataset
    # Other args from log
    # args.distill_losses = ['x_to_ent:0.5', 'cka:0.5']
    args.distill_losses = ['cka_per_snapshot:0.5', 'rel_mse:0.5']
    args.train_from_scratch = False
    args.inverse = True
    args.bidirectional = True

    # # Residual RGCN setting
    args.use_anchor = True
    args.anchor_weight = 0.5
    args.transfer_x_to_ent = True
    args.self_loop = False

    args.use_selective_embeddings = True

    args.normalize_by_numrel = True

    args.trial = 841
    args.gpu = 1

    # Normalize by numrel RGCN setting
    # args.normalize_by_numrel = True
    # args.use_anchor = False
    # args.transfer_x_to_ent = False
    # args.self_loop = True

    # Setup logger
    import logging
    logging.basicConfig(level=logging.INFO)
    args.logger = logging.getLogger()

    
    # Setup paths
    data_path = '/NAS/seungwon/CKGE_dataset'
    args.data_path = os.path.join(data_path, args.dataset)
    
    # Initialize hub, which creates the KG, model and logger.
    hub = Hub(args)
    kg = hub.kg
    model = hub.model

    # Create output directory
    folder_path = os.path.abspath('')
    date_str = datetime.now().strftime('%Y%m%d')
    output_dir = os.path.join(folder_path, 'pickle_files', args.dataset, date_str)
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")

    # Loop through snapshots
    num_snapshots = args.snapshot_num
    model.eval()

    for i in range(num_snapshots):
        print(f"Processing Snapshot {i}...")
        args.snapshot = i
        args.snapshot_test = i

        model.pre_snapshot()

        # Load Checkpoint via Hub helper
        checkpoint_path = f'/NAS/seungwon/MyRGCN_CL/output/best_models/{args.decoder}/{i}/best_mrr_model_{args.trial}.pth'
        if not os.path.exists(checkpoint_path):
            print(f"Checkpoint not found: {checkpoint_path}")
            continue

        print(f"Loading checkpoint: {checkpoint_path}")
        hub.load_checkpoint(checkpoint_path)
        
        # Prepare DataLoader
        dataset = TestDataset(args, kg)
        data_loader = DataLoader(dataset,
                               shuffle=False,
                               batch_size=args.batch_size,
                               collate_fn=dataset.collate_fn,
                               pin_memory=True)
                               
        if args.cl.lower() == 'replay' or args.cl.lower() == 'replay_ewc':
             edge_index, edge_type = kg.combined_snapshots[args.snapshot].edge_index, kg.combined_snapshots[args.snapshot].edge_type
        else:
             edge_index, edge_type = kg.snapshots[args.snapshot].edge_index, kg.snapshots[args.snapshot].edge_type

        # Get embeddings
        # model(edge_index, edge_type) usually returns all entity embeddings
        with torch.no_grad():
             x = model(edge_index, edge_type)

        results = {}
        entity_rank = {}
        
        print("Starting evaluation loop...")
        for idx_b, batch in enumerate(data_loader):
            head, rel, tail, label = batch
            head = head.to(args.gpu)
            rel = rel.to(args.gpu)
            tail = tail.to(args.gpu)
            label = label.to(args.gpu)

            with torch.no_grad():
                pred = model.predict(x, head, rel)
                
                b_range = torch.arange(pred.size()[0], device=args.gpu)
                target_pred = pred[b_range, tail]
                pred = torch.where(label.byte(), -torch.ones_like(pred) * 10000000, pred)
                pred[b_range, tail] = target_pred

                # Rank
                # We need rank of the target tail.
                # argsort usually is ascending. 
                # descending=True means highest score first.
                # We want index of target in sorted list.
                
                # ranks logic from model_process.py:
                # ranks = 1 + torch.argsort(torch.argsort(pred, dim=1, descending=True), dim=1, descending=False)[b_range, tail]
                
                ranks = 1 + torch.argsort(torch.argsort(pred, dim=1, descending=True), dim=1, descending=False)[b_range, tail]
                ranks = ranks.float()

                results['count'] = torch.numel(ranks) + results.get('count', 0.0)
                results['mr'] = torch.sum(ranks).item() + results.get('mr', 0.0)
                results['mrr'] = torch.sum(1.0 / ranks).item() + results.get('mrr', 0.0)
                for k in range(10):
                    results['hits{}'.format(k + 1)] = torch.numel(ranks[ranks <= (k + 1)]) + results.get(
                        'hits{}'.format(k + 1), 0.0)

                for idx in b_range:
                    h = head[idx].item()
                    t = tail[idx].item()
                    rank = ranks[idx].cpu().item()

                    if h not in entity_rank.keys():
                        entity_rank[h] = []
                    entity_rank[h].append(rank)
                    if t not in entity_rank.keys():
                        entity_rank[t] = []
                    entity_rank[t].append(rank)

        count = float(results['count'])
        for key, val in results.items():
            results[key] = round(val / count, 4)
        print(f'{i} MRR: {results["mrr"]}, Hits@1: {results["hits1"]}, Hits@10: {results["hits10"]}')

        # Save pickle
        save_file = os.path.join(output_dir, f'per_entity_rank_{i}.pickle')
        print(f"Saving to {save_file}")
        with open(save_file, 'wb') as f:
            pickle.dump(entity_rank, f)

        if i < args.snapshot_num - 1:
            hub.next_snapshot_setting()
            
    print("Done!")

if __name__ == "__main__":
    save_per_entity_rank()
