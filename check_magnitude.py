import os
import sys
import logging
import torch
import numpy as np

from src.parse_args import args
from src.data_load.KnowledgeGraph import KnowledgeGraph
from src.model.GCN.RGCN import RGCN

def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)-8s: %(message)s', stream=sys.stdout)
    args.logger = logging.getLogger()
    
    data_path = '/NAS/seungwon/CKGE_dataset'
    args.dataset = 'ENTITY'
    args.data_path = os.path.join(data_path, args.dataset)
    args.gpu = 0
    args.emb_dim = 200
    args.hid_dim = 200
    args.trial = 500
    args.decoder = 'DistMult'
    args.gcn = 'FastRGCN'
    args.cl = 'distill'
    args.transfer_x_to_ent = True
    args.use_anchor = True
    args.epoch_num = 100
    args.snapshot_test = 0
    args.valid = False
    
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(int(args.gpu))
    
    print("Initialize Knowledge Graph...")
    kg = KnowledgeGraph(args)
    for i in range(args.snapshot_num):
        if i > 0:
            kg.load_data(i)
    
    for ss_id in range(1, args.snapshot_num):
        args.snapshot = ss_id
        
        # Load Model
        model = RGCN(args, kg, ss_id)
        model.to(device)
        
        model_path = os.path.join(args.save_path, args.decoder, str(ss_id), f'best_mrr_model_{args.trial}.pth')
        if not os.path.exists(model_path):
            print(f"Skipping Snapshot {ss_id}, model not found at {model_path}.")
            continue
            
        print(f"Loading checkpoint {model_path} for Snapshot {ss_id}...")
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['state_dict'], strict=False)
        
        # prev_num_entities = kg.snapshots[ss_id - 1].num_entities
        prev_num_entities = 2909
        current_num_entities = kg.snapshots[ss_id].num_entities
        
        edge_index = kg.snapshots[ss_id].edge_index
        
        node_degrees = torch.bincount(edge_index[0], minlength=current_num_entities) + torch.bincount(edge_index[1], minlength=current_num_entities)
        prev_entities_degrees = node_degrees[:prev_num_entities].float()
        
        inactive_mask = (prev_entities_degrees == 0)
        inactive_entities = torch.nonzero(inactive_mask).squeeze(-1)
        
        # k = max(1, int(0.1 * prev_num_entities))
        # topk_values, topk_indices = torch.topk(prev_entities_degrees, k)
        # threshold = topk_values[-1].item()
        threshold = 1
        
        active_mask = (prev_entities_degrees >= threshold)
        # active_mask = ((prev_entities_degrees) <= 10 & (prev_entities_degrees > 0))
        active_entities = torch.nonzero(active_mask).squeeze(-1)
        
        embeddings = model.entity_embedding.weight.detach()
        
        active_embeddings = embeddings[active_entities]
        inactive_embeddings = embeddings[inactive_entities]
        
        active_mag = torch.norm(active_embeddings, p=2, dim=1).mean().item() if len(active_entities) > 0 else 0.0
        inactive_mag = torch.norm(inactive_embeddings, p=2, dim=1).mean().item() if len(inactive_entities) > 0 else 0.0
        
        print(f"Snapshot {ss_id}:")
        print(f"  Prev Entity count: {prev_num_entities}")
        # print(f"  Active Entities (>= {threshold} degree): {len(active_entities)} | Average Magnitude: {active_mag:.4f}")
        print(f"  Active Entities (10 >= degree > 0): {len(active_entities)} | Average Magnitude: {active_mag:.4f}")
        print(f"  Inactive Entities (degree == 0): {len(inactive_entities)}   | Average Magnitude: {inactive_mag:.4f}")
        print("-" * 50)

if __name__ == '__main__':
    main()
