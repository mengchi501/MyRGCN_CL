from src.parse_args import args
from src.data_load.data_loader import TrainDataset, TestDataset
from src.utils import local_sampling
from src.utils import build_virtual_edges as util_build_virtual_edges
import numpy as np

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import time
import pickle
import os
from datetime import datetime

class TrainBatchProcessor():
    def __init__(self, args, kg):
        self.args = args
        self.kg = kg

        self.dataset = TrainDataset(args, kg)

        if self.args.build_edge_per_batch:
            batch_size = self.args.batch_size
        else:
            batch_size = len(self.dataset)

        self.data_loader = DataLoader(self.dataset,
                                     shuffle=True,
                                    #  shuffle=False,
                                     batch_size = batch_size,
                                     collate_fn=self.dataset.collate_fn,
                                    #  generator=torch.Generator().manual_seed(int(args.seed)),
                                     pin_memory=True)
        self.args.logger.info(f'batch size of Train DataLoader: {self.data_loader.batch_size}')

        self.print_edge_info = False

    def inject_raw_entities(self, model):
        """Inject the model's raw_entities into the dataset for neg-sampling tracking."""
        if getattr(self.args, 'save_neg_sampling_info', False):
            raw = getattr(model, 'raw_entities', None)
            if raw is not None and len(raw) > 0:
                self.dataset.raw_entities_set = set(raw.cpu().tolist())
                self.dataset.raw_entity_neg_count = {}  # reset counter each snapshot
            else:
                self.dataset.raw_entities_set = set()

    def build_virtual_edges(self, model, edge_index, edge_type):
        """Read precomputed virtual edges from the snapshot (set by model.pre_snapshot())."""
        snapshot = self.kg.snapshots[self.args.snapshot]
        self.virtual_edge_index = snapshot.virtual_edge_index
        self.virtual_edge_type = snapshot.virtual_edge_type


    
    def process_epoch(self, model, optimizer):
        model.train()

        start_time = time.time()

        if self.args.cl.lower() == 'replay' or self.args.cl.lower() == 'replay_ewc':
            if self.args.epoch == 0:
                print('combined_snapshots')
            edge_index, edge_type = self.kg.combined_snapshots[self.args.snapshot].edge_index, self.kg.combined_snapshots[self.args.snapshot].edge_type # tensor(2, 2 * num_triples), tensor(2 * num_triples)
        else:
            if self.args.epoch == 0:
                print('just snapshots')
            edge_index, edge_type = self.kg.snapshots[self.args.snapshot].edge_index, self.kg.snapshots[self.args.snapshot].edge_type # tensor(2, 2 * num_triples), tensor(2 * num_triples)

        if self.args.build_edge_at_train:
            edge_index = edge_index[:, :edge_index.shape[1]//2]
            edge_type = edge_type[:edge_type.shape[0]//2]

        if not self.args.build_edge_per_batch:
            if getattr(self.args, 'keep_master_edge', False) and getattr(self.args, 'virtual_master', False):
                master_num = getattr(self.args, 'master_num', 1)
                master_mask = torch.zeros_like(edge_type, dtype=torch.bool)
                for i in range(master_num):
                    m_id = self.kg.relation2id[f'MASTER_REL_{i}']
                    m_inv_id = self.kg.relation2id.get(f'MASTER_REL_{i}_inv', -1)
                    master_mask |= (edge_type == m_id)
                    if m_inv_id != -1:
                        master_mask |= (edge_type == m_inv_id)
                
                non_master_mask = ~master_mask
                
                master_edge_index = edge_index[:, master_mask]
                master_edge_type = edge_type[master_mask]
                
                non_master_edge_index = edge_index[:, non_master_mask]
                non_master_edge_type = edge_type[non_master_mask]
                
                if self.args.local_sampling:
                    sample_edge_index, sample_edge_type = local_sampling(non_master_edge_index, non_master_edge_type, self.args.local_sample_size, self.args.split_ratio)
                else:
                    total_size = non_master_edge_type.shape[0]
                    sample_size = int(total_size * self.args.split_ratio)
                    sample_idx = torch.randperm(total_size)[:sample_size]
                    sample_edge_index = non_master_edge_index[:, sample_idx]
                    sample_edge_type = non_master_edge_type[sample_idx]
                    
                sample_edge_index = torch.cat([sample_edge_index, master_edge_index], dim=1)
                sample_edge_type = torch.cat([sample_edge_type, master_edge_type], dim=0)
        
            else:
                if self.args.local_sampling:
                    sample_edge_index, sample_edge_type = local_sampling(edge_index, edge_type, self.args.local_sample_size, self.args.split_ratio)
                else:
                    total_size = int(edge_type.shape[0])
                    sample_size = int(total_size * self.args.split_ratio)

                    sample_idx = torch.randperm(total_size)[:sample_size]
                    sample_edge_index = edge_index[:, sample_idx]
                    sample_edge_type = edge_type[sample_idx]

            if self.args.build_edge_at_train:
                # Add inverse edges to the sampled graph
                inv_edge_index = sample_edge_index[[1, 0], :]
                inv_edge_type = sample_edge_type + 1

                sample_edge_index = torch.cat([sample_edge_index, inv_edge_index], dim=1)
                sample_edge_type = torch.cat([sample_edge_type, inv_edge_type], dim=0)

            if self.args.virtual_edge and self.virtual_edge_index is not None:
                if self.args.virtual_edge_per_epoch:
                    self.build_virtual_edges(model, edge_index, edge_type)

                if self.args.virtual_edge_split_ratio < 1.0:
                    total_size = int(self.virtual_edge_type.shape[0])
                    v_sample_size = int(total_size * self.args.virtual_edge_split_ratio)
                    v_sample_idx = torch.randperm(total_size)[:v_sample_size]
                    
                    v_sample_edge_index = self.virtual_edge_index[:, v_sample_idx]
                    v_sample_edge_type = self.virtual_edge_type[v_sample_idx]

                    if not self.print_edge_info:
                        print(f'original sampled edges: {sample_edge_index.shape[1]}, virtual edges: {v_sample_edge_index.shape[1]}, total edges: {sample_edge_index.shape[1] + v_sample_edge_index.shape[1]}')
                        self.print_edge_info = True

                    sample_edge_index = torch.cat([sample_edge_index, v_sample_edge_index], dim=1)
                    sample_edge_type = torch.cat([sample_edge_type, v_sample_edge_type], dim=0)

                else:
                    sample_edge_index = torch.cat([sample_edge_index, self.virtual_edge_index], dim=1)
                    sample_edge_type = torch.cat([sample_edge_type, self.virtual_edge_type], dim=0)

                # Remove any duplicate (head, tail, relation) triplets
                combined = torch.cat([sample_edge_index, sample_edge_type.unsqueeze(0)], dim=0)
                unique = torch.unique(combined, dim=1)
                sample_edge_index = unique[:2, :]
                sample_edge_type = unique[2, :]

        total_loss = 0.0
        for idx_b, batch in enumerate(self.data_loader):
            bh, br, bt, by = batch # batch = (batch_size, 4)

            if getattr(self.args, 'build_edge_per_batch', False):
                seeds = torch.cat([bh, bt]).unique().to(edge_index.device)
                
                # 1-hop
                mask1_h = torch.isin(edge_index[0], seeds)
                mask1_t = torch.isin(edge_index[1], seeds)
                mask1 = mask1_h | mask1_t
                
                hop1_nodes = torch.cat([edge_index[0][mask1], edge_index[1][mask1]]).unique()
                
                # 2-hop
                mask2_h = torch.isin(edge_index[0], hop1_nodes)
                mask2_t = torch.isin(edge_index[1], hop1_nodes)
                mask2 = mask2_h | mask2_t
                
                candidate_edge_index = edge_index[:, mask2]
                candidate_edge_type = edge_type[mask2]
                
                total_size = candidate_edge_type.shape[0]
                sample_size = int(total_size * self.args.split_ratio)
                sample_idx = torch.randperm(total_size, device=candidate_edge_index.device)[:sample_size]
                
                batch_sample_edge_index = candidate_edge_index[:, sample_idx]
                batch_sample_edge_type = candidate_edge_type[sample_idx]
            else:
                batch_sample_edge_index = sample_edge_index
                batch_sample_edge_type = sample_edge_type

            optimizer.zero_grad()
 
            if self.args.raw_x_sim:
                x, processed = model(batch_sample_edge_index, batch_sample_edge_type)
            else:
                x = model(batch_sample_edge_index, batch_sample_edge_type)
            
            if self.args.raw_x_sim:
                raw_emb = model.entity_embedding.weight
                target = torch.ones(processed.shape[0]).to(self.args.gpu)
                sim_loss = F.cosine_embedding_loss(raw_emb, processed, target) * 0.1
                # Add the cosine similarity loss to encourage similarity between raw and RGCN-processed embeddings
            
            bh = bh.to(self.args.gpu, non_blocking=True)
            br = br.to(self.args.gpu, non_blocking=True)
            bt = bt.to(self.args.gpu, non_blocking=True)
            by = by.to(self.args.gpu, non_blocking=True)
            batch_loss = model.loss(x,
                                    bh,
                                    br,
                                    bt,
                                    by if by is not None else by,
                                    batch_sample_edge_index,
                                    batch_sample_edge_type).float()

            if self.args.raw_x_sim:
                batch_loss += sim_loss

            if self.args.x_rel_sim:
                batch_loss += F.cosine_embedding_loss(x[bh, :], model.relation_embedding[br, :], torch.ones(bh.shape[0]).to(self.args.gpu))

            '''update'''
            batch_loss.backward()
            optimizer.step()
            total_loss += batch_loss.item()
            # '''post processing'''
            # model.epoch_post_processing(bh.size(0))

        # if 'ewc' in self.args.cl.lower():
        #     for n, p in model.named_parameters():
        #         n = n.replace('.', '_')
        #         model.fisher[n] /= len(self.kg.snapshots[self.args.snapshot].train_new)

        end_time = time.time()
        train_epoch_time = end_time - start_time

        return total_loss, train_epoch_time

    def save_neg_sampling_info(self):
        """Save raw_entity negative sampling counts to a pickle file."""
        if not getattr(self.args, 'save_neg_sampling_info', False):
            return
        if not self.dataset.raw_entities_set:
            return
        save_dir = '/NAS/seungwon/MyRGCN_CL/pickle_files/negative_sampling'
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f'neg_count_ss{self.args.snapshot}_{self.args.trial}.pkl')
        with open(save_path, 'wb') as f:
            pickle.dump(self.dataset.raw_entity_neg_count, f)
        print(f'[NegSampling] Saved raw_entity neg count for snapshot {self.args.snapshot} -> {save_path}')

class RGCNTrainBatchProcessor():
    def __init__(self, args, kg):
        self.args = args
        self.kg = kg

        self.dataset = TrainDataset(args, kg)
        self.data_loader = DataLoader(self.dataset,
                                     shuffle=True,
                                     batch_size=int(self.args.train_batch_size),
                                     collate_fn=self.dataset.collate_fn,
                                    #  generator=torch.Generator().manual_seed(int(args.seed)),
                                     pin_memory=True)
        self.args.logger.info(f'batch size of Train DataLoader: {self.data_loader.batch_size}')
        
        # Pre-process adjacency list for efficient sampling
        self.adj = {}
        for item in self.dataset.facts_new[self.args.snapshot]:
            h, r, t = item['fact']
            if h not in self.adj: self.adj[h] = []
            if t not in self.adj: self.adj[t] = []
            self.adj[h].append((h, r, t))
            self.adj[t].append((h, r, t))

    def get_2hop_neighbors(self, seeds):
        candidate_triples = set()
        current_seeds = set(seeds.tolist())
        visited_entities = set(seeds.tolist()) 
        
        # Hop 1
        next_seeds = set()
        for seed in current_seeds:
            if seed in self.adj:
                for triple in self.adj[seed]:
                    candidate_triples.add(triple)
                    h, r, t = triple
                    neighbor = t if h == seed else h
                    if neighbor not in visited_entities:
                        next_seeds.add(neighbor)
                        visited_entities.add(neighbor)
        
        # Hop 2
        for seed in next_seeds:
            if seed in self.adj:
                for triple in self.adj[seed]:
                    candidate_triples.add(triple)
        
        return list(candidate_triples)

    def process_epoch(self, model, optimizer):
        model.train()

        start_time = time.time()

        total_loss = 0.0
        for idx_b, batch in enumerate(self.data_loader):
            bh, br, bt, by = batch 

            # On-the-fly 2-hop sampling
            seeds = torch.cat([bh, bt]).unique()
            candidate_triples = self.get_2hop_neighbors(seeds)
            
            limit = self.args.train_batch_size
            if len(candidate_triples) > limit:
                indices = np.random.choice(len(candidate_triples), limit, replace=False)
                sampled_triples = [candidate_triples[i] for i in indices]
            else:
                sampled_triples = candidate_triples
            
            if len(sampled_triples) > 0:
                edge_h = [t[0] for t in sampled_triples]
                edge_t = [t[2] for t in sampled_triples]
                edge_type_list = [t[1] for t in sampled_triples]
                
                edge_index = torch.LongTensor([edge_h, edge_t]).to(self.args.gpu)
                edge_type = torch.LongTensor(edge_type_list).to(self.args.gpu)
            else:
                edge_index = torch.LongTensor([[],[]]).to(self.args.gpu)
                edge_type = torch.LongTensor([]).to(self.args.gpu)

            optimizer.zero_grad()
 
            if self.args.raw_x_sim:
                x, processed = model(edge_index, edge_type)
            else:
                x = model(edge_index, edge_type)
            
            if self.args.raw_x_sim:
                raw_emb = model.entity_embedding.weight
                target = torch.ones(processed.shape[0]).to(self.args.gpu)
                sim_loss = F.cosine_embedding_loss(raw_emb, processed, target)
                # Add the cosine similarity loss to encourage similarity between raw and RGCN-processed embeddings
            
            bh = bh.to(self.args.gpu, non_blocking=True)
            br = br.to(self.args.gpu, non_blocking=True)
            bt = bt.to(self.args.gpu, non_blocking=True)
            by = by.to(self.args.gpu, non_blocking=True)
            batch_loss = model.loss(x,
                                    bh,
                                    br,
                                    bt,
                                    by if by is not None else by,
                                    edge_index,
                                    edge_type).float()

            if self.args.raw_x_sim:
                batch_loss += sim_loss

            '''update'''
            batch_loss.backward()
            optimizer.step()
            total_loss += batch_loss.item()
            # '''post processing'''
            # model.epoch_post_processing(bh.size(0))

        # if 'ewc' in self.args.cl.lower():
        #     for n, p in model.named_parameters():
        #         n = n.replace('.', '_')
        #         model.fisher[n] /= len(self.kg.snapshots[self.args.snapshot].train_new)

        end_time = time.time()
        train_epoch_time = end_time - start_time

        return total_loss, train_epoch_time
    
class EvalBatchProcessor():
    def __init__(self, args, kg):
        self.args = args
        self.kg = kg
        self.batch_size = self.args.batch_size

        self.dataset = TestDataset(args, kg)
        self.data_loader = DataLoader(self.dataset,
                                      shuffle=False,
                                      batch_size=self.batch_size,
                                    #   batch_size=len(self.dataset),
                                      collate_fn=self.dataset.collate_fn,
                                    #   generator=torch.Generator().manual_seed(int(args.seed)),
                                      pin_memory=True)
        self.args.logger.info(f'batch size of Test DataLoader: {self.data_loader.batch_size}')
        
    def process_epoch(self, model):
        model.eval()

        if not self.args.valid:
            print(f'Start evaluation of Test set {self.args.snapshot_test}')

        if self.args.cl.lower() == 'replay' or self.args.cl.lower() == 'replay_ewc':
            edge_index, edge_type = self.kg.combined_snapshots[self.args.snapshot].edge_index, self.kg.combined_snapshots[self.args.snapshot].edge_type # tensor(2, 2 * num_triples), tensor(2 * num_triples)
        else:
            edge_index, edge_type = self.kg.snapshots[self.args.snapshot].edge_index, self.kg.snapshots[self.args.snapshot].edge_type # tensor(2, 2 * num_triples), tensor(2 * num_triples)

        result = model(edge_index, edge_type)
        if isinstance(result, tuple):
            x = result[0]  # final embeddings
        else:
            x = result 

        # if not self.args.valid:
            # x = x[:self.kg.snapshots[self.args.snapshot].num_entities]

        results = dict()

        entity_mrr = dict()
        entity_rank = dict()

        # raw_entities rank tracking for save_neg_sampling_info
        raw_entities_set = set()
        if (getattr(self.args, 'save_neg_sampling_info', False)
                and not self.args.valid
                and not getattr(self.args, 'test_FWT', False)):
            raw = getattr(model, 'raw_entities', None)
            if raw is not None and len(raw) > 0:
                raw_entities_set = set(raw.cpu().tolist())
        # entity_id -> list of ranks (for triples where this raw_entity is head or tail)
        raw_entity_test_ranks = {e: [] for e in raw_entities_set}

        for idx_b, batch in enumerate(self.data_loader):
            head, rel, tail, label = batch
            head = head.to(self.args.gpu) # (num_queries) 
            rel = rel.to(self.args.gpu) # (num_queries)
            tail = tail.to(self.args.gpu) # (num_queries)
            label = label.to(self.args.gpu) # (num_queries, num_entities), ground truth entity들만 1로 표시됨 

            pred = model.predict(x, head, rel) # (num_queries, num_entities)

            b_range = torch.arange(pred.size()[0], device=self.args.gpu)
            target_pred = pred[b_range, tail]
            pred = torch.where(label.byte(), -torch.ones_like(pred) * 10000000, pred)

            pred[b_range, tail] = target_pred

            '''rank all candidate entities'''
            ranks = 1 + torch.argsort(torch.argsort(pred, dim=1, descending=True), dim=1, descending=False)[
                b_range, tail]
            '''get results'''
            ranks = ranks.float()
            results['count'] = torch.numel(ranks) + results.get('count', 0.0)
            results['mr'] = torch.sum(ranks).item() + results.get('mr', 0.0)
            results['mrr'] = torch.sum(1.0 / ranks).item() + results.get('mrr', 0.0)
            for k in range(10):
                results['hits{}'.format(k + 1)] = torch.numel(ranks[ranks <= (k + 1)]) + results.get(
                    'hits{}'.format(k + 1), 0.0)

            if not self.args.valid and not self.args.test_FWT:
                for idx in b_range:
                    h = head[idx].item()
                    t = tail[idx].item()
                    rank = ranks[idx].cpu().item() # 수정 

                    if h not in entity_rank.keys():
                        entity_rank[h] = []
                    entity_rank[h].append(rank)
                    if t not in entity_rank.keys():
                        entity_rank[t] = []
                    entity_rank[t].append(rank)

                    # Track ranks for triples that contain raw_entities
                    if raw_entities_set:
                        if h in raw_entities_set:
                            raw_entity_test_ranks[h].append(rank)
                        if t in raw_entities_set:
                            raw_entity_test_ranks[t].append(rank)

        # if not args.valid and not args.test_FWT:
        #     folder_path = os.path.abspath('')
        #     date = datetime.now().strftime('%Y%m%d/')

        #     if not os.path.exists(os.path.join(folder_path, 'pickle_files', self.args.dataset, date)):
        #         os.mkdir(os.path.join(folder_path, 'pickle_files', self.args.dataset, date))
        #     if not os.path.exists(os.path.join(folder_path, 'pickle_files', self.args.dataset, date, 'per_entity_rank_{}.pickle'.format(self.args.snapshot_test))):
        #         print(f'Saving per entity rank for {self.args.snapshot_test}')
        #         with open(os.path.join(folder_path, 'pickle_files', self.args.dataset, date, 'per_entity_rank_{}.pickle'.format(self.args.snapshot_test)), 'wb') as f:
        #             pickle.dump(entity_rank, f)     

        # Save raw_entity test ranks for this snapshot
        if raw_entities_set:
            save_dir = '/NAS/seungwon/MyRGCN_CL/pickle_files/negative_sampling'
            os.makedirs(save_dir, exist_ok=True)
            # trained on args.snapshot, evaluated on args.snapshot_test
            save_path = os.path.join(
                save_dir,
                f'raw_entity_test_ranks_train{self.args.snapshot}_test{self.args.snapshot_test}_{self.args.trial}.pkl'
            )
            with open(save_path, 'wb') as f:
                pickle.dump(raw_entity_test_ranks, f)
            print(f'[NegSampling] Saved raw_entity test ranks (train ss={self.args.snapshot}, test ss={self.args.snapshot_test}) -> {save_path}')

        count = float(results['count'])
        for key, val in results.items():
            results[key] = round(val / count, 4)

        return results