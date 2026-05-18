from src.parse_args import args
from src.data_load.data_loader import TrainDataset, TestDataset
from src.model.VAE.aug_utils import get_augmented_embeddings

import numpy as np

import torch
from torch.utils.data import DataLoader

import time
import pickle
import os
from datetime import datetime

class TrainBatchProcessorVAE():
    def __init__(self, args, kg):
        self.args = args
        self.kg = kg

        self.dataset = TrainDataset(args, kg)
        self.data_loader = DataLoader(self.dataset,
                                     shuffle=True,
                                    #  shuffle=False,
                                    #  batch_size=int(self.args.batch_size),
                                     batch_size = len(self.dataset),
                                     collate_fn=self.dataset.collate_fn,
                                    #  generator=torch.Generator().manual_seed(int(args.seed)),
                                     pin_memory=True)
        self.args.logger.info(f'batch size of Train DataLoader: {self.data_loader.batch_size}')
    
    def process_epoch(self, model, optimizer):
        model.train()
        optimizer.zero_grad()

        start_time = time.time()

        edge_index, edge_type = self.kg.snapshots[self.args.snapshot].edge_index, self.kg.snapshots[self.args.snapshot].edge_type # tensor(2, 2 * num_triples), tensor(2 * num_triples)
        
        if getattr(self.args, 'keep_master_edge', False) and getattr(self.args, 'virtual_master', False):
            master_rel_id = self.kg.relation2id['MASTER_REL']
            master_rel_inv_id = self.kg.relation2id.get('MASTER_REL_inv', -1)
            
            master_mask = (edge_type == master_rel_id) | (edge_type == master_rel_inv_id)
            non_master_mask = ~master_mask
            
            master_edge_index = edge_index[:, master_mask]
            master_edge_type = edge_type[master_mask]
            
            non_master_edge_index = edge_index[:, non_master_mask]
            non_master_edge_type = edge_type[non_master_mask]
            
            total_size = non_master_edge_type.shape[0]
            sample_size = int(total_size * self.args.split_ratio)
            sample_idx = torch.randperm(total_size)[:sample_size]
            
            sample_edge_index = torch.cat([non_master_edge_index[:, sample_idx], master_edge_index], dim=1)
            sample_edge_type = torch.cat([non_master_edge_type[sample_idx], master_edge_type], dim=0)
        else:
            total_size = int(edge_type.shape[0])
            sample_size = int(total_size * self.args.split_ratio)

            sample_idx = torch.randperm(total_size)[:sample_size]
            sample_edge_index = edge_index[:, sample_idx]
            sample_edge_type = edge_type[sample_idx]

        h_lists = []
        for k in range(self.args.sample_num):
            augmented_embeddings = get_augmented_embeddings(model.vae, model.entity_embedding.weight, self.kg.snapshots[self.args.snapshot].num_entities)
            h_lists.append(model(augmented_embeddings, sample_edge_index, sample_edge_type))
        
        total_loss = 0.0
        
        for k in range(self.args.sample_num):
            for idx_b, batch in enumerate(self.data_loader):
                bh, br, bt, by = batch # batch = (batch_size, 4)
                
                bh = bh.to(self.args.gpu, non_blocking=True)
                br = br.to(self.args.gpu, non_blocking=True)
                bt = bt.to(self.args.gpu, non_blocking=True)
                by = by.to(self.args.gpu, non_blocking=True)
                batch_loss = model.loss(h_lists[k],
                                        bh,
                                        br,
                                        bt,
                                        by if by is not None else by).float()

                total_loss += batch_loss

        total_loss /= self.args.sample_num
        total_loss.backward()
        optimizer.step()

        '''post processing'''
        model.epoch_post_processing(bh.size(0))

        # if 'ewc' in self.args.cl.lower():
        #     for n, p in model.named_parameters():
        #         n = n.replace('.', '_')
        #         model.fisher[n] /= len(self.kg.snapshots[self.args.snapshot].train_new)

        end_time = time.time()
        train_epoch_time = end_time - start_time

        return total_loss.item(), train_epoch_time
    
class EvalBatchProcessorVAE():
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
        with torch.no_grad():
            model.eval()

            if self.args.valid:
                print(f'Start evaluation of Validation set of {self.args.snapshot}')
            else:
                print(f'Start evaluation of Test set {self.args.snapshot_test}')

            edge_index, edge_type = self.kg.snapshots[self.args.snapshot].edge_index, self.kg.snapshots[self.args.snapshot].edge_type # tensor(2, 2 * num_triples), tensor(2 * num_triples)
            augmented_embeddings = get_augmented_embeddings(model.vae, model.entity_embedding.weight, self.kg.snapshots[self.args.snapshot].num_entities)

            x = model(augmented_embeddings, edge_index, edge_type) # (num_entities, emb_dim) 

            results = dict()

            entity_mrr = dict()
            entity_rank = dict()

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

            if not args.valid and not args.test_FWT:
                folder_path = os.path.abspath('')
                date = datetime.now().strftime('%Y%m%d/')

                if not os.path.exists(os.path.join(folder_path, 'pickle_files', self.args.dataset, date)):
                    os.mkdir(os.path.join(folder_path, 'pickle_files', self.args.dataset, date))
                if not os.path.exists(os.path.join(folder_path, 'pickle_files', self.args.dataset, date, 'per_entity_rank_{}.pickle'.format(self.args.snapshot_test))):
                    print(f'Saving per entity rank for {self.args.snapshot_test}')
                    with open(os.path.join(folder_path, 'pickle_files', self.args.dataset, date, 'per_entity_rank_{}.pickle'.format(self.args.snapshot_test)), 'wb') as f:
                        pickle.dump(entity_rank, f)     

            count = float(results['count'])
            for key, val in results.items():
                results[key] = round(val / count, 4)

            return results