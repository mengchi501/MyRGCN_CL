import torch
import numpy as np
import pickle
import torch.nn.functional as F
from src.model.GCN.RGCN import RGCN
from src.utils import build_facts, build_augmented_facts, build_augmented_facts2, build_pseudo_triples, build_virtual_edges

import copy

class DistillRGCN(RGCN):
    def __init__(self, args, kg, ss_id=0):
        super(DistillRGCN, self).__init__(args, kg, ss_id)

        self.hook_handles = []
        self.masked_entities = None
        self.grad_scale_handle = None

        self.freeze_entities = True
        self.freeze_relations = True
        self.freeze_rgcn = False

        self.active_losses = set()
        self.distill_losses = []

        self.printed_valid_samples = False
        
        self.loss_map = {
            'logit': self.logit_distill_loss,
            'logit2': self.logit_distill_loss2,
            'logit3': self.logit_distill_loss3,
            'cos': self.cos_distill_loss,
            'geometry': self.geometry_distill_loss,
            'dualview': self.dualview_distill_loss,
            'x_to_ent_cossim': self.x_to_ent_cossim,
            'x_to_ent_mse': self.x_to_ent_mse,
            'local': self.local_distill_loss,
            'anchor': self.anchor_loss,
            'ent': self.ent_distill_loss,
            'x_mse': self.x_mse_loss,
            'x_mse_selective': self.x_mse_selective_loss,
            'x_norm_mse': self.x_norm_mse_loss,
            'x_huber': self.x_huber_loss,
            'prototype': self.prototype_distill_loss,
            'test': self.distill_loss_test,
            'cka': self.cka_distill_loss,
            'cka_cossim': self.cka_cossim_distill_loss,
            'cka_ent_rel': self.cka_ent_rel_distill_loss,
            'cka_rel': self.cka_rel,
            'cka_total': self.cka_total_distill_loss,
            'cka_total2': self.cka_total_distill_loss2,
            'cka_per_snapshot': self.cka_per_snapshot,
            'cka_per_snapshot2': self.cka_per_snapshot2,
            'cka_per_snapshot_total': self.cka_per_snapshot_total,
            'cka_kl_divergence': self.cka_kl_divergence,
            'cka_upper': self.cka_upper_distill_loss,
            'cka_raw_entities': self.cka_raw_entities,
            'cossim_kl': self.cossim_kl,
            'query_cossim_kl': self.query_cossim_kl_loss,
            'true_cossim': self.true_cossim_loss,
            'cossim_cka': self.cossim_cka_loss,
            'cossim_cka_raw': self.cossim_cka_raw_loss,
            'cossim_cka_abs_pres': self.cossim_cka_abs_pres_loss,
            'x_cossim': self.x_cossim_loss,
            'x_mag': self.x_mag_loss,
            'rel_cossim': self.rel_cossim_loss,
            'rel_mse': self.rel_mse_loss,
            'rel_huber': self.rel_huber_loss
        }

        if args.distill_losses:
            active_weights = []
            for item in args.distill_losses:
                try:
                    name, weight = item.split(':')
                    weight = float(weight)
                    active_weights.append(weight)
                    if name in self.loss_map:
                        self.distill_losses.append((name, weight, self.loss_map[name]))
                        self.active_losses.add(name)
                    else:
                        print(f"Warning: Unknown distillation loss type: {name}")
                except ValueError:
                    print(f"Error parsing distill loss argument: {item}. Format should be name:weight")
            self.args.logger.info(f'Active distillation losses: {self.active_losses}')
            self.args.logger.info(f'Weight for distillation losses: {active_weights}')

    def pre_snapshot(self):
        super().pre_snapshot()

        self.printed_valid_samples = False

        if self.args.snapshot > 0:
            # self.masked_entities = self.get_masked_entities()

            if self.args.use_selective_embeddings:
                edge_index = self.kg.snapshots[self.args.snapshot].edge_index
                edge_type = self.kg.snapshots[self.args.snapshot].edge_type
                prev_ent_num = self.kg.snapshots[self.args.snapshot - 1].num_entities

                num_relation_types = torch.zeros(prev_ent_num)

                for i in range(prev_ent_num):
                    num_relation_types[i] = torch.unique(edge_type[edge_index[1] == i]).size(0)

                self.raw_entities = torch.where(num_relation_types == 0)[0]

                # print(self.raw_entities)
            
            if self.args.augment_fixed and self.args.snapshot >= self.args.snapshot_start:
                if self.args.augment_train_logit == 'pseudo':
                    if self.args.augment_method == 1:
                        self.fixed_aug_data = build_augmented_facts(self.kg, int(len(self.kg.snapshots[self.args.snapshot - 1].train_new) * self.args.augment_ratio))
                    else:  # augment_method == 2
                        self.fixed_aug_data = build_augmented_facts2(self.kg, int(len(self.kg.snapshots[self.args.snapshot - 1].train_new) * self.args.augment_ratio))
                else:
                    if self.args.augment_method == 1:
                        self.fixed_aug_data = build_augmented_facts(self.kg, int(self.args.augment_num), teacher=self)
                    else:  # augment_method == 2
                        self.fixed_aug_data = build_augmented_facts2(self.kg, int(self.args.augment_num), teacher=self)
                if self.args.save_logit_data:
                    with open(f'/NAS/seungwon/MyRGCN_CL/pickle_files/logit_train_data/augment/snapshot_{self.args.snapshot}_{self.args.trial}.pkl', 'wb') as f:
                        pickle.dump(self.fixed_aug_data.cpu(), f)
                    self.args.logger.info(f'Save fixed augmented data for snapshot {self.args.snapshot}')

            if self.args.use_memory_replay:
                mem_data = torch.LongTensor(self.kg.snapshots[self.args.snapshot].train_memory).to(self.args.gpu)
                heads = mem_data[:, 0]
                rels = mem_data[:, 1]
                memory_pairs = torch.stack([heads, rels], dim=1)
                self.memory_replay_data = torch.unique(memory_pairs, dim=0)
                self.args.logger.info(f'Loaded memory replay data for snapshot {self.args.snapshot}')
            if self.args.use_custom_data:
                with open(f'/NAS/seungwon/MyRGCN_CL/pickle_files/logit_train_data/custom/snapshot_{self.args.snapshot}.pkl', 'rb') as f:
                    self.custom_data = pickle.load(f).to(self.args.gpu)
                self.args.logger.info(f'Loaded custom data for snapshot {self.args.snapshot}')
            if self.args.uniform_sample:
                file_path = f'/NAS/seungwon/MyRGCN_CL/pickle_files/logit_train_data/size_{self.args.uniform_size}/snapshot_{self.args.snapshot}.pkl'
                with open(file_path, 'rb') as f:
                    self.uniform_sample_data = pickle.load(f).to(self.args.gpu)
                self.args.logger.info(f'Loaded uniform sample data for snapshot {self.args.snapshot} from {file_path}')

        if self.args.train_with_pseudo_triple:
            v_edges = self.kg.snapshots[self.args.snapshot].virtual_edge_index
            v_types = self.kg.snapshots[self.args.snapshot].virtual_edge_type
            if v_edges is not None and v_types is not None:
                train_new = self.kg.snapshots[self.args.snapshot].train_new
                pseudo_triples = torch.stack([v_edges[0], v_types, v_edges[1]], dim=1)

                # Subsample to at most pseudo_triple_num triples
                num_pseudo = pseudo_triples.shape[0]
                limit = int(self.args.pseudo_triple_num)
                if num_pseudo > limit:
                    perm = torch.randperm(num_pseudo)[:limit]
                    pseudo_triples = pseudo_triples[perm]
                self.pseudo_triples = pseudo_triples

                self.args.logger.info(f'Save pseudo triples for snapshot {self.args.snapshot} ({self.pseudo_triples.shape[0]} triples)')
                self.kg.snapshots[self.args.snapshot].train_with_pseudo_triple = np.vstack((train_new, np.array(self.pseudo_triples.cpu())))
                self.args.logger.info(f'Save train_with_pseudo_triple for snapshot {self.args.snapshot}')


        if 'local' in self.active_losses:
            edge_index = self.kg.snapshots[self.args.snapshot].edge_index

            self.neighbors = []

            for u in range(self.kg.snapshots[self.args.snapshot].num_entities):
                src = edge_index[1][edge_index[0] == u]
                dst = edge_index[0][edge_index[1] == u]

                neigh = torch.cat([src, dst])
                neigh = torch.unique(neigh)

                self.neighbors.append(neigh)
            self.args.logger.info(f'Save neighbors for snapshot {self.args.snapshot}')
        
        if self.args.use_grad_scale:
            self.register_grad_scale_hook()

    def register_grad_scale_hook(self):
        if self.grad_scale_handle:
            self.grad_scale_handle.remove()
            self.grad_scale_handle = None

        if self.args.snapshot > 0:
            num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
            
            curr_edge_index = self.kg.snapshots[self.args.snapshot].edge_index
            prev_edge_index = self.kg.snapshots[self.args.snapshot - 1].edge_index
            
            scale = torch.ones(self.kg.snapshots[self.args.snapshot].num_entities).to(self.args.gpu)
            
            for u in range(num_old_ent):
                curr_src = curr_edge_index[1][curr_edge_index[0] == u]
                curr_dst = curr_edge_index[0][curr_edge_index[1] == u]
                curr_neigh = torch.cat([curr_src, curr_dst])
                curr_neigh = torch.unique(curr_neigh)
                
                prev_src = prev_edge_index[1][prev_edge_index[0] == u]
                prev_dst = prev_edge_index[0][prev_edge_index[1] == u]
                prev_neigh = torch.cat([prev_src, prev_dst])
                prev_neigh = torch.unique(prev_neigh)
                
                curr_deg = len(curr_neigh)
                prev_deg = len(prev_neigh)

                if prev_deg > 0:
                    scale[u] = curr_deg / prev_deg
            
            def hook(grad):
                return grad * scale.unsqueeze(1)
            
            self.grad_scale_handle = self.entity_embedding.weight.register_hook(hook)
            self.args.logger.info(f"Registered gradient scaling hook for old entities ({num_old_ent})")

    def forward_with_embedding(self, entity_embedding, edge_index, edge_type):
        x = entity_embedding
        for i, conv in enumerate(self.convs):
            if self.args.gcn != 'gcn':
                x = conv(edge_index=edge_index, edge_type=edge_type, x=x)
            else:
                x = conv(edge_index=edge_index, x=x)
            
            if i < self.args.num_layers - 1:
                x = self.activ_func(x)
                x = F.dropout(x, p=self.args.dropout_general, training=self.training)
        
        return x

    def distill_loss(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        rel_emb_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)

        distill_loss = F.mse_loss(x[:self.kg.snapshots[self.args.snapshot - 1].num_entities], x_old) + F.mse_loss(self.relation_embedding[:self.kg.snapshots[self.args.snapshot - 1].num_relations], rel_emb_old)
        return distill_loss

    # def logit_distill_loss(self, x):
    #     x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
    #     rel_emb_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)

    #     with open(f'/NAS/seungwon/MyRGCN_CL/pickle_files/memory/trial20_{self.args.snapshot - 1}.pkl', 'rb') as f:
    #         sample_triples = torch.tensor(pickle.load(f)).to(self.args.gpu)
        
    #     head = sample_triples[:, 0]
    #     rel = sample_triples[:, 1]
    #     tail = sample_triples[:, 2]

    #     num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities

    #     teacher_scores = self.decoder.predict(x_old, rel_emb_old, head, rel, self.kg) # (num_samples, num_entities)
    #     student_scores = self.decoder.predict(x[:num_old_ent], self.relation_embedding, head, rel, self.kg) # (num_samples, num_entities)

    #     # Calculate KL Divergence Loss
    #     # Input: Log probabilities of student (Q)
    #     # Target: Probabilities of teacher (P)
    #     log_student_probs = F.log_softmax(student_scores, dim=1)
    #     teacher_probs = F.softmax(teacher_scores, dim=1)

    #     # KL(P || Q) = sum(P * (log P - log Q)) = sum(P * log P) - sum(P * log Q)
    #     # nn.KLDivLoss expects input as log_probs and target as probs (if log_target=False).
    #     # reduction='batchmean' divides by batch size, which is mathematically correct for KL divergence averaged over samples.
    #     loss = F.kl_div(log_student_probs, teacher_probs, reduction='batchmean')
        
    #     return loss

    def logit_distill_loss(self, x, head, rel, tail):
        chunk_size = self.args.batch_size

        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        num_old_rel = self.kg.snapshots[self.args.snapshot - 1].num_relations

        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        rel_emb_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)

        if getattr(self.args, 'prev_train_logit', False):
            prev_train_data = self.kg.snapshots[self.args.snapshot - 1].train_new
            prev_train_data = torch.LongTensor(prev_train_data).to(self.args.gpu)
            head = prev_train_data[:, 0]
            rel = prev_train_data[:, 1]
            tail = prev_train_data[:, 2]

        total_loss = 0.0
        num_valid_samples = 0
        num_samples = head.size(0)

        for i in range(0, num_samples, chunk_size):
            head_chunk = head[i : i + chunk_size]
            rel_chunk = rel[i : i + chunk_size]
            tail_chunk = tail[i : i + chunk_size]

            # Filter out entities/relations that didn't exist in the previous snapshot
            mask = (head_chunk < num_old_ent) & (rel_chunk < num_old_rel) & (tail_chunk < num_old_ent)

            if not mask.any():
                continue

            head_chunk = head_chunk[mask]
            rel_chunk = rel_chunk[mask]
            # tail_chunk = tail_chunk[mask] # Not used for prediction but good for consistency checking if needed

            teacher_scores = self.decoder.predict(
                x_old, 
                rel_emb_old, 
                head_chunk, 
                rel_chunk, 
                self.kg
            )
            
            student_scores = self.decoder.predict(
                x[:num_old_ent], 
                self.relation_embedding[:num_old_rel], 
                head_chunk, 
                rel_chunk, 
                self.kg
            )

            if getattr(self.args, 'decoupled', False) and self.args.logit_top_k > 0:
                mask = torch.zeros_like(teacher_scores, dtype=torch.bool)
                _, top_indices = torch.topk(teacher_scores, k=self.args.logit_top_k, dim=1)
                mask.scatter_(1, top_indices, True)
                
                teacher_probs = F.softmax(teacher_scores / self.args.temperature, dim=1)
                student_probs = F.softmax(student_scores / self.args.temperature, dim=1)
                
                teacher_pt = teacher_probs[mask].view(teacher_probs.size(0), -1).sum(dim=1, keepdim=True)
                teacher_pnt = teacher_probs[~mask].view(teacher_probs.size(0), -1).sum(dim=1, keepdim=True)
                
                student_pt = student_probs[mask].view(student_probs.size(0), -1).sum(dim=1, keepdim=True)
                student_pnt = student_probs[~mask].view(student_probs.size(0), -1).sum(dim=1, keepdim=True)
                
                teacher_binary = torch.cat([teacher_pt, teacher_pnt], dim=1)
                student_binary = torch.cat([student_pt, student_pnt], dim=1)
                
                log_student_binary = torch.log(student_binary + 1e-8)
                tckd_loss = F.kl_div(log_student_binary, teacher_binary, reduction='sum')
                
                teacher_scores_nt = teacher_scores[~mask].view(teacher_scores.size(0), -1)
                student_scores_nt = student_scores[~mask].view(student_scores.size(0), -1)
                
                log_student_probs_nt = F.log_softmax(student_scores_nt / self.args.temperature, dim=1)
                teacher_probs_nt = F.softmax(teacher_scores_nt / self.args.temperature, dim=1)
                
                nckd_loss = F.kl_div(log_student_probs_nt, teacher_probs_nt, reduction='sum')
                
                chunk_loss = self.args.decoupled_target * tckd_loss + self.args.decoupled_nontarget * nckd_loss
            elif self.args.logit_top_k > 0:
                teacher_scores, top_indices = torch.topk(teacher_scores, k=self.args.logit_top_k, dim=1)
                student_scores = student_scores.gather(1, top_indices)

                log_student_probs = F.log_softmax(student_scores / self.args.temperature, dim=1)
                teacher_probs = F.softmax(teacher_scores / self.args.temperature, dim=1)
                
                chunk_loss = F.kl_div(log_student_probs, teacher_probs, reduction='sum')
            elif self.args.threshold_logit > 0:
                mask = teacher_scores > self.args.threshold_logit
                
                row_has_true = mask.any(dim=1, keepdim=True)
                max_mask = teacher_scores == teacher_scores.max(dim=1, keepdim=True)[0]
                mask = mask | (~row_has_true & max_mask)

                masked_teacher_scores = teacher_scores.masked_fill(~mask, -1e9)
                masked_student_scores = student_scores.masked_fill(~mask, -1e9)
                
                log_student_probs = F.log_softmax(masked_student_scores / self.args.temperature, dim=1)
                teacher_probs = F.softmax(masked_teacher_scores / self.args.temperature, dim=1)
                
                chunk_loss = F.kl_div(log_student_probs, teacher_probs, reduction='sum')
            else:
                log_student_probs = F.log_softmax(student_scores / self.args.temperature, dim=1)
                teacher_probs = F.softmax(teacher_scores / self.args.temperature, dim=1)
                
                chunk_loss = F.kl_div(log_student_probs, teacher_probs, reduction='sum')
            total_loss += chunk_loss
            num_valid_samples += head_chunk.size(0)

        if num_valid_samples == 0:
            return torch.tensor(0.0).to(self.args.gpu)

        return total_loss / num_valid_samples

    def logit_distill_loss2(self, x, head, rel, tail):
        chunk_size = self.args.batch_size
        # The predict() call materialises a (num_queries, num_entities, emb_dim)
        # tensor even under no_grad(), so we use a smaller chunk size here to
        # avoid OOM.  Override with --distill_chunk_size N if needed.
        # distill_chunk_size = getattr(self.args, 'distill_chunk_size', 32)

        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        num_old_rel = self.kg.snapshots[self.args.snapshot - 1].num_relations

        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        rel_emb_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)

        if self.args.prev_train_logit:
            prev_train_data = build_facts(self.kg.snapshots[self.args.snapshot - 1].train_new)
            head = prev_train_data[:, 0]
            rel = prev_train_data[:, 1]
        elif self.args.augment_train_logit:
            if self.args.augment_fixed:
                aug_train_data = self.fixed_aug_data
            elif self.args.augment_train_logit == 'pseudo':
                if self.args.augment_method == 1:
                    aug_train_data = build_augmented_facts(self.kg, int(len(self.kg.snapshots[self.args.snapshot - 1].train_new) * self.args.augment_ratio))
                else:  # augment_method == 2
                    aug_train_data = build_augmented_facts2(self.kg, int(len(self.kg.snapshots[self.args.snapshot - 1].train_new) * self.args.augment_ratio))
            else:
                if self.args.augment_method == 1:
                    aug_train_data = build_augmented_facts(self.kg, int(self.args.augment_num), teacher=self)
                else:  # augment_method == 2
                    aug_train_data = build_augmented_facts2(self.kg, int(self.args.augment_num), teacher=self)
            
            if getattr(self.args, 'filter_logit_data', False):
                curr_train_data = self.kg.snapshots[self.args.snapshot].train_new
                if isinstance(curr_train_data, list):
                    curr_train_data = np.array(curr_train_data)
                elif torch.is_tensor(curr_train_data):
                    curr_train_data = curr_train_data.cpu().numpy()
                
                num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
                new_ent_mask = curr_train_data[:, 2] >= num_old_ent
                filtered_pairs = curr_train_data[new_ent_mask][:, :2]
                filtered_pairs_set = set(map(tuple, filtered_pairs.tolist()))
                
                if torch.is_tensor(aug_train_data):
                    aug_pairs = aug_train_data[:, :2].cpu().numpy()
                    mask = torch.tensor([tuple(p) not in filtered_pairs_set for p in aug_pairs], dtype=torch.bool, device=aug_train_data.device)
                else:
                    aug_pairs = np.array(aug_train_data)[:, :2]
                    mask = np.array([tuple(p) not in filtered_pairs_set for p in aug_pairs])
                
                aug_train_data = aug_train_data[mask]

            head = aug_train_data[:, 0]
            rel = aug_train_data[:, 1]
        elif self.args.use_memory_replay:
            mem_train_data = self.memory_replay_data
            head = mem_train_data[:, 0]
            rel = mem_train_data[:, 1]
        elif self.args.use_custom_data:
            head = self.custom_data[:, 0]
            rel = self.custom_data[:, 1]
        elif self.args.uniform_sample:
            head = self.uniform_sample_data[:, 0]
            rel = self.uniform_sample_data[:, 1]
        if self.args.unique:
            unique_head_rel = torch.unique(torch.stack([head, rel], dim=1), dim=0)
            head = unique_head_rel[:, 0]
            rel = unique_head_rel[:, 1]

        if getattr(self.args, 'filter_train_logit', False):
            # The batch interleaves 1 positive + neg_ratio negatives per training fact.
            # Stride by (neg_ratio + 1) to keep only the positive samples.
            step = self.args.neg_ratio + 1
            pos_idx = torch.arange(0, head.size(0), step, device=head.device)
            head = head[pos_idx]
            rel = rel[pos_idx]
            tail = tail[pos_idx]

        total_loss = 0.0
        num_valid_samples = 0
        num_samples = head.size(0)

        # for i in range(0, num_samples, distill_chunk_size):
        #     head_chunk = head[i : i + distill_chunk_size]
        #     rel_chunk = rel[i : i + distill_chunk_size]
        for i in range(0, num_samples, chunk_size):
            head_chunk = head[i : i + chunk_size]
            rel_chunk = rel[i : i + chunk_size]

            # Filter out entities/relations that didn't exist in the previous snapshot
            mask = (head_chunk < num_old_ent) & (rel_chunk < num_old_rel) # tail에 대해서는 계산하지 않음, 어차피 평가할 때 head, rel로만 할 것
            
            if not mask.any():
                continue

            head_chunk = head_chunk[mask]
            rel_chunk = rel_chunk[mask]
            # tail_chunk = tail_chunk[mask] # Not used for prediction but good for consistency checking if needed

            with torch.no_grad():
                teacher_scores = self.decoder.predict(
                    x_old,
                    rel_emb_old,
                    head_chunk,
                    rel_chunk,
                    self.kg
                )

            student_scores = self.decoder.predict(
                x, 
                self.relation_embedding[:num_old_rel], 
                head_chunk, 
                rel_chunk, 
                self.kg
            )

            student_scores_new_ent = student_scores[:, num_old_ent:]
            student_scores = student_scores[:, :num_old_ent]

            if self.args.std_logit:
                teacher_scores = (teacher_scores - teacher_scores.mean(dim=1, keepdim=True)) / (teacher_scores.std(dim=1, keepdim=True) + 1e-8)
                student_scores = (student_scores - student_scores.mean(dim=1, keepdim=True)) / (student_scores.std(dim=1, keepdim=True) + 1e-8)

            if getattr(self.args, 'decoupled', False) and self.args.logit_top_k > 0:
                mask = torch.zeros_like(teacher_scores, dtype=torch.bool)
                _, top_indices = torch.topk(teacher_scores, k=self.args.logit_top_k, dim=1)
                mask.scatter_(1, top_indices, True)
                
                
                if self.args.binary_decoupled:
                    teacher_probs = F.softmax(teacher_scores / self.args.temperature_target, dim=1)
                    student_probs = F.softmax(student_scores / self.args.temperature_target, dim=1)

                    teacher_pt = teacher_probs[mask].view(teacher_probs.size(0), -1).sum(dim=1, keepdim=True)
                    teacher_pnt = teacher_probs[~mask].view(teacher_probs.size(0), -1).sum(dim=1, keepdim=True)
                    
                    student_pt = student_probs[mask].view(student_probs.size(0), -1).sum(dim=1, keepdim=True)
                    student_pnt = student_probs[~mask].view(student_probs.size(0), -1).sum(dim=1, keepdim=True)
                
                    teacher_binary = torch.cat([teacher_pt, teacher_pnt], dim=1)
                    student_binary = torch.cat([student_pt, student_pnt], dim=1)
                    
                    log_student_binary = torch.log(student_binary + 1e-8)
                    tckd_loss = F.kl_div(log_student_binary, teacher_binary, reduction='sum')
                else:
                    teacher_t = teacher_scores[mask].view(teacher_scores.size(0), -1)
                    student_t = student_scores[mask].view(student_scores.size(0), -1)
                    
                    log_student_t = F.log_softmax(student_t / self.args.temperature_target, dim=1)
                    teacher_t = F.softmax(teacher_t / self.args.temperature_target, dim=1)
                    
                    tckd_loss = F.kl_div(log_student_t, teacher_t, reduction='sum')
                
                teacher_scores_nt = teacher_scores[~mask].view(teacher_scores.size(0), -1)
                student_scores_nt = student_scores[~mask].view(student_scores.size(0), -1)
                
                log_student_probs_nt = F.log_softmax(student_scores_nt / self.args.temperature_non_target, dim=1)
                teacher_probs_nt = F.softmax(teacher_scores_nt / self.args.temperature_non_target, dim=1)
                
                nckd_loss = F.kl_div(log_student_probs_nt, teacher_probs_nt, reduction='sum')
                
                chunk_loss = self.args.decoupled_target * tckd_loss + self.args.decoupled_nontarget * nckd_loss
            elif not self.args.decoupled and self.args.logit_top_k > 0:
                teacher_scores, top_indices = torch.topk(teacher_scores, k=self.args.logit_top_k, dim=1)
                student_scores = student_scores.gather(1, top_indices)

                if self.args.cossim_logit:
                    target = torch.ones(student_scores.size(0)).to(self.args.gpu)
                    chunk_loss = F.cosine_embedding_loss(student_scores, teacher_scores, target, reduction='sum')
                else:
                    log_student_probs = F.log_softmax(student_scores / self.args.temperature, dim=1)
                    teacher_probs = F.softmax(teacher_scores / self.args.temperature, dim=1)
                    
                    chunk_loss = F.kl_div(log_student_probs, teacher_probs, reduction='sum')
            elif self.args.use_threshold_logit:
                mask = teacher_scores > self.args.threshold_logit
                
                row_has_true = mask.any(dim=1, keepdim=True)
                max_mask = teacher_scores == teacher_scores.max(dim=1, keepdim=True)[0]
                mask = mask | (~row_has_true & max_mask)

                masked_teacher_scores = teacher_scores.masked_fill(~mask, -1e9)
                masked_student_scores = student_scores.masked_fill(~mask, -1e9)
                
                log_student_probs = F.log_softmax(masked_student_scores / self.args.temperature, dim=1)
                teacher_probs = F.softmax(masked_teacher_scores / self.args.temperature, dim=1)
                
                chunk_loss = F.kl_div(log_student_probs, teacher_probs, reduction='sum')
            elif self.args.sep_logit:
                chunk_loss = 0
                for h in range(self.args.snapshot):
                    start_idx = 0 if h == 0 else self.kg.snapshots[h - 1].num_entities
                    end_idx = self.kg.snapshots[h].num_entities
                    sep_teacher_scores = teacher_scores[start_idx:end_idx]
                    sep_student_scores = student_scores[start_idx:end_idx]

                    log_student_probs = F.log_softmax(sep_student_scores / self.args.temperature, dim=1)
                    teacher_probs = F.softmax(sep_teacher_scores / self.args.temperature, dim=1)

                    chunk_loss += F.kl_div(log_student_probs, teacher_probs, reduction='sum')
            else: 
                if self.args.norm_logit: # Normalized Logit distillation 
                    target = torch.ones(student_scores.size(0)).to(self.args.gpu)
                    chunk_loss = F.cosine_embedding_loss(student_scores, teacher_scores, target, reduction='sum')
                elif not self.args.reverse_kl: # General Logit distillation 
                    log_student_probs = F.log_softmax(student_scores / self.args.temperature, dim=1)
                    teacher_probs = F.softmax(teacher_scores / self.args.temperature, dim=1)
                    
                    chunk_loss = F.kl_div(log_student_probs, teacher_probs, reduction='sum')
                else: # Reverse KL 
                    if self.args.dynamic_distill:
                        logit_stu_max, _ = student_scores.max(dim=1, keepdim=True)
                        logit_tea_max, _ = teacher_scores.max(dim=1, keepdim=True)

                        T_stu = 2 * (logit_stu_max / (logit_tea_max+logit_stu_max)) * self.args.temperature
                        T_tea = 2 * (logit_tea_max / (logit_tea_max+logit_stu_max)) * self.args.temperature

                        log_p_tea = F.softmax(teacher_scores / T_tea, dim=1)
                        p_stu = F.softmax(student_scores / T_stu, dim=1)
                        
                        chunk_loss = F.kl_div(log_p_tea, p_stu, reduction='sum')
                    else:
                        log_teacher_probs = F.log_softmax(teacher_scores / self.args.temperature, dim=1)
                        student_probs = F.softmax(student_scores / self.args.temperature, dim=1)
                    
                        chunk_loss = F.kl_div(log_teacher_probs, student_probs, reduction='sum')
            
            # Matching old & new entity logit scores
            if self.args.matching_old_new == 'mmd':
                mmd_loss = self.mmd_loss(student_scores, student_scores_new_ent)
                total_loss += mmd_loss
            elif self.args.matching_old_new == 'moment':
                moment_loss = self.moment_loss(student_scores, student_scores_new_ent)
                total_loss += moment_loss

            total_loss += chunk_loss
            num_valid_samples += head_chunk.size(0)

        if num_valid_samples == 0:
            return torch.tensor(0.0).to(self.args.gpu)

        if not self.printed_valid_samples:
            self.args.logger.info(f'num_valid_samples: {num_valid_samples}')
            # self.args.logger.info(f'num_entity_types: {torch.unique(head).size(0)}')
            # self.args.logger.info(f'num_relation_types: {torch.unique(rel).size(0)}')

            unique_heads, head_counts = torch.unique(head, return_counts=True)
            unique_relations, rel_counts = torch.unique(rel, return_counts=True)

            snapshot_head_cnt = [0] * self.args.snapshot
            snapshot_appearance_sum = [0.0] * self.args.snapshot  # sum of counts per snapshot
            for h, c in zip(unique_heads, head_counts):
                s = self.is_snapshot_entity(h, self.args.snapshot)
                snapshot_head_cnt[s] += 1
                snapshot_appearance_sum[s] += c.item()
            
            head_avg_appearance = head_counts.float().mean().item()
            head_std_appearance = head_counts.float().std().item()

            self.args.logger.info(f'  num_entity_types: {unique_heads.size(0)}')
            self.args.logger.info(f'  Average appearance in head: {head_avg_appearance:.4f}')
            self.args.logger.info(f'  Std dev of appearance in head: {head_std_appearance:.4f}')
            self.args.logger.info(f'  snapshot cnt: {" ".join(list(map(str, snapshot_head_cnt)))}')

            snapshot_rel_cnt = [0] * self.args.snapshot
            snapshot_appearance_sum = [0.0] * self.args.snapshot  # sum of counts per snapshot
            for r, c in zip(unique_relations, rel_counts):
                s = self.is_snapshot_relation(r, self.args.snapshot)
                snapshot_rel_cnt[s] += 1
                snapshot_appearance_sum[s] += c.item()
            
            rel_avg_appearance = rel_counts.float().mean().item()
            rel_std_appearance = rel_counts.float().std().item()

            self.args.logger.info(f'  num_relation_types: {unique_relations.size(0)}')
            self.args.logger.info(f'  Average appearance in rel: {rel_avg_appearance:.4f}')
            self.args.logger.info(f'  Std dev of appearance in rel: {rel_std_appearance:.4f}')
            self.args.logger.info(f'  snapshot cnt: {" ".join(list(map(str, snapshot_rel_cnt)))}')

            self.printed_valid_samples = True

        return total_loss / num_valid_samples

    def logit_distill_loss3(self, x, head, rel, tail):
        chunk_size = self.args.batch_size

        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        num_old_rel = self.kg.snapshots[self.args.snapshot - 1].num_relations

        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        rel_emb_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)

        if self.args.prev_train_logit:
            prev_train_data = build_facts(self.kg.snapshots[self.args.snapshot - 1].train_new)
            head = prev_train_data[:, 0]
            rel = prev_train_data[:, 1]
        elif self.args.augment_train_logit:
            if self.args.augment_fixed:
                aug_train_data = self.fixed_aug_data
            elif self.args.augment_train_logit == 'pseudo':
                if self.args.augment_method == 1:
                    aug_train_data = build_augmented_facts(self.kg, int(len(self.kg.snapshots[self.args.snapshot - 1].train_new) * self.args.augment_ratio))
                else:  # augment_method == 2
                    aug_train_data = build_augmented_facts2(self.kg, int(len(self.kg.snapshots[self.args.snapshot - 1].train_new) * self.args.augment_ratio))
            else:
                if self.args.augment_method == 1:
                    aug_train_data = build_augmented_facts(self.kg, int(self.args.augment_num), teacher=self)
                else:  # augment_method == 2
                    aug_train_data = build_augmented_facts2(self.kg, int(self.args.augment_num), teacher=self)
            
            if getattr(self.args, 'filter_logit_data', False):
                curr_train_data = self.kg.snapshots[self.args.snapshot].train_new
                if isinstance(curr_train_data, list):
                    curr_train_data = np.array(curr_train_data)
                elif torch.is_tensor(curr_train_data):
                    curr_train_data = curr_train_data.cpu().numpy()
                
                num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
                new_ent_mask = curr_train_data[:, 2] >= num_old_ent
                filtered_pairs = curr_train_data[new_ent_mask][:, :2]
                filtered_pairs_set = set(map(tuple, filtered_pairs.tolist()))
                
                if torch.is_tensor(aug_train_data):
                    aug_pairs = aug_train_data[:, :2].cpu().numpy()
                    mask = torch.tensor([tuple(p) not in filtered_pairs_set for p in aug_pairs], dtype=torch.bool, device=aug_train_data.device)
                else:
                    aug_pairs = np.array(aug_train_data)[:, :2]
                    mask = np.array([tuple(p) not in filtered_pairs_set for p in aug_pairs])
                
                aug_train_data = aug_train_data[mask]

            head = aug_train_data[:, 0]
            rel = aug_train_data[:, 1]
        elif self.args.use_memory_replay:
            mem_train_data = self.memory_replay_data
            head = mem_train_data[:, 0]
            rel = mem_train_data[:, 1]
        elif self.args.use_custom_data:
            head = self.custom_data[:, 0]
            rel = self.custom_data[:, 1]
        elif self.args.uniform_sample:
            head = self.uniform_sample_data[:, 0]
            rel = self.uniform_sample_data[:, 1]
        if self.args.unique:
            unique_head_rel = torch.unique(torch.stack([head, rel], dim=1), dim=0)
            head = unique_head_rel[:, 0]
            rel = unique_head_rel[:, 1]

        if getattr(self.args, 'filter_train_logit', False):
            step = self.args.neg_ratio + 1
            pos_idx = torch.arange(0, head.size(0), step, device=head.device)
            head = head[pos_idx]
            rel = rel[pos_idx]
            tail = tail[pos_idx]

        total_loss = 0.0
        num_valid_samples = 0
        num_samples = head.size(0)

        tau = getattr(self.args, 'temperature', 1.0)
        alpha = getattr(self.args, 'alpha', 1.0)
        beta = getattr(self.args, 'beta', 1.0)

        def Z_score(logits):
            mean = logits.mean(dim=1, keepdim=True)
            stdv = logits.std(dim=1, keepdim=True)
            return (logits - mean) / (1e-7 + stdv)

        for i in range(0, num_samples, chunk_size):
            head_chunk = head[i : i + chunk_size]
            rel_chunk = rel[i : i + chunk_size]

            mask = (head_chunk < num_old_ent) & (rel_chunk < num_old_rel)
            
            if not mask.any():
                continue

            head_chunk = head_chunk[mask]
            rel_chunk = rel_chunk[mask]

            with torch.no_grad():
                teacher_scores = self.decoder.predict(
                    x_old,
                    rel_emb_old,
                    head_chunk,
                    rel_chunk,
                    self.kg
                )

            student_scores = self.decoder.predict(
                x, 
                self.relation_embedding[:num_old_rel], 
                head_chunk, 
                rel_chunk, 
                self.kg
            )

            # Calculate the Inter-Class Distillation Loss:
            q_t_inter = F.softmax(Z_score(teacher_scores) / tau, dim=1)
            q_s_inter = F.softmax(Z_score(student_scores)[:, :num_old_ent] / tau, dim=1)
            kld_inter = F.kl_div(torch.log(q_s_inter + 1e-8), q_t_inter, reduction='none')
            L_inter = (kld_inter.sum(dim=1, keepdim=True) * (tau ** 2)).mean()

            # Calculate the Intra-Class Distillation Loss:
            q_t_intra = F.softmax(Z_score(teacher_scores.t()) / tau, dim=1)
            q_s_intra = F.softmax(Z_score(student_scores.t())[:num_old_ent, :] / tau, dim=1)
            kld_intra = F.kl_div(torch.log(q_s_intra + 1e-8), q_t_intra, reduction='none')
            L_intra = (kld_intra.sum(dim=1, keepdim=True) * (tau ** 2)).mean()

            chunk_loss = alpha * L_inter + beta * L_intra

            total_loss += chunk_loss * head_chunk.size(0)
            num_valid_samples += head_chunk.size(0)

        if num_valid_samples == 0:
            return torch.tensor(0.0).to(self.args.gpu)

        if not self.printed_valid_samples:
            self.args.logger.info(f'num_valid_samples: {num_valid_samples}')
            unique_heads, head_counts = torch.unique(head, return_counts=True)
            unique_relations, rel_counts = torch.unique(rel, return_counts=True)

            snapshot_head_cnt = [0] * self.args.snapshot
            snapshot_appearance_sum = [0.0] * self.args.snapshot
            for h, c in zip(unique_heads, head_counts):
                s = self.is_snapshot_entity(h, self.args.snapshot)
                snapshot_head_cnt[s] += 1
                snapshot_appearance_sum[s] += c.item()
            
            head_avg_appearance = head_counts.float().mean().item()
            head_std_appearance = head_counts.float().std().item()

            self.args.logger.info(f'  num_entity_types: {unique_heads.size(0)}')
            self.args.logger.info(f'  Average appearance in head: {head_avg_appearance:.4f}')
            self.args.logger.info(f'  Std dev of appearance in head: {head_std_appearance:.4f}')
            self.args.logger.info(f'  snapshot cnt: {" ".join(list(map(str, snapshot_head_cnt)))}')

            snapshot_rel_cnt = [0] * self.args.snapshot
            snapshot_appearance_sum = [0.0] * self.args.snapshot
            for r, c in zip(unique_relations, rel_counts):
                s = self.is_snapshot_relation(r, self.args.snapshot)
                snapshot_rel_cnt[s] += 1
                snapshot_appearance_sum[s] += c.item()
            
            rel_avg_appearance = rel_counts.float().mean().item()
            rel_std_appearance = rel_counts.float().std().item()

            self.args.logger.info(f'  num_relation_types: {unique_relations.size(0)}')
            self.args.logger.info(f'  Average appearance in rel: {rel_avg_appearance:.4f}')
            self.args.logger.info(f'  Std dev of appearance in rel: {rel_std_appearance:.4f}')
            self.args.logger.info(f'  snapshot cnt: {" ".join(list(map(str, snapshot_rel_cnt)))}')

            self.printed_valid_samples = True

        return total_loss / num_valid_samples

    def cos_distill_loss(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        rel_emb_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)

        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        num_old_rel = self.kg.snapshots[self.args.snapshot - 1].num_relations

        distill_loss = F.cosine_embedding_loss(x[:num_old_ent], x_old, torch.ones(x_old.shape[0]).to(self.args.gpu)) + F.cosine_embedding_loss(self.relation_embedding[:num_old_rel], rel_emb_old, torch.ones(rel_emb_old.shape[0]).to(self.args.gpu))
        return distill_loss

    def cka_distill_loss(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        
        x_new = x[:num_old_ent]
        
        # Center the features (columns)
        x_old_centered = x_old - x_old.mean(dim=0, keepdim=True)
        x_new_centered = x_new - x_new.mean(dim=0, keepdim=True)
        
        # Compute Linear CKA
        # HSIC(K, L) = ||Y^T X||_F^2
        numerator = torch.norm(torch.mm(x_new_centered.t(), x_old_centered), p='fro').pow(2)
        
        # HSIC(K, K) = ||X^T X||_F^2
        denom1 = torch.norm(torch.mm(x_new_centered.t(), x_new_centered), p='fro')
        denom2 = torch.norm(torch.mm(x_old_centered.t(), x_old_centered), p='fro')
        
        cka = numerator / (denom1 * denom2)
        
        return 1 - cka

    def cka_cossim_distill_loss(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        
        x_new = x[:num_old_ent]
        
        # Center the features (columns)
        if self.args.center_cka:
            x_old = x_old - x_old.mean(dim=0, keepdim=True)
            x_new = x_new - x_new.mean(dim=0, keepdim=True)
        
        # Calculate Gram matrices (Linear Kernel): K = X X^T
        gram_old = torch.mm(x_old, x_old.t())
        gram_new = torch.mm(x_new, x_new.t())
        
        loss = F.cosine_embedding_loss(gram_old, gram_new, torch.ones(gram_old.shape[0]).to(self.args.gpu))

        return loss

    def cka_ent_rel_distill_loss(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        
        x_new = x[:num_old_ent]
        
        # Center the features (columns)
        x_old_centered = x_old - x_old.mean(dim=0, keepdim=True)
        x_new_centered = x_new - x_new.mean(dim=0, keepdim=True)
        
        # Calculate Gram matrices (Linear Kernel): K = X X^T
        gram_old = torch.mm(x_old_centered, x_old_centered.t())
        gram_new = torch.mm(x_new_centered, x_new_centered.t())
        
        x_loss = F.cosine_embedding_loss(gram_old, gram_new, torch.ones(gram_old.shape[0]).to(self.args.gpu))

        rel_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)
        num_old_rel = self.kg.snapshots[self.args.snapshot - 1].num_relations
        rel_new = self.relation_embedding[:num_old_rel]

        rel_old_centered = rel_old - rel_old.mean(dim=0, keepdim=True)
        rel_new_centered = rel_new - rel_new.mean(dim=0, keepdim=True)

        rel_gram_old = torch.mm(rel_old_centered, rel_old_centered.t())
        rel_gram_new = torch.mm(rel_new_centered, rel_new_centered.t())

        rel_loss = F.cosine_embedding_loss(rel_gram_old, rel_gram_new, torch.ones(rel_gram_old.shape[0]).to(self.args.gpu))

        return x_loss + rel_loss

    def cka_total_distill_loss(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        x_new = x[:num_old_ent]

        x_old_centered = x_old - x_old.mean(dim=0, keepdim=True)
        x_new_centered = x_new - x_new.mean(dim=0, keepdim=True)

        rel_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)
        num_old_rel = self.kg.snapshots[self.args.snapshot - 1].num_relations
        rel_new = self.relation_embedding[:num_old_rel]

        rel_old_centered = rel_old - rel_old.mean(dim=0, keepdim=True)
        rel_new_centered = rel_new - rel_new.mean(dim=0, keepdim=True)

        # total_old = torch.cat([x_old, rel_old], dim=0)
        # total_new = torch.cat([x_new, rel_new], dim=0)

        # total_old_centered = total_old - total_old.mean(dim=0, keepdim=True)
        # total_new_centered = total_new - total_new.mean(dim=0, keepdim=True)

        total_old_centered = torch.cat([x_old_centered, rel_old_centered], dim=0)
        total_new_centered = torch.cat([x_new_centered, rel_new_centered], dim=0)

        total_gram_old = torch.mm(total_old_centered, total_old_centered.t())
        total_gram_new = torch.mm(total_new_centered, total_new_centered.t())

        total_loss = F.cosine_embedding_loss(total_gram_old, total_gram_new, torch.ones(total_gram_old.shape[0]).to(self.args.gpu))

        return total_loss

    def cka_total_distill_loss2(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        rel_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)

        loss = 0.0

        ent_row_start = 0
        rel_row_start = 0
        for i in range(self.args.snapshot):
            ent_row_old = x_old[ent_row_start:self.kg.snapshots[i].num_entities]
            ent_row_old_centered = ent_row_old - ent_row_old.mean(dim=0, keepdim=True)
            ent_row_new = x[ent_row_start:self.kg.snapshots[i].num_entities]
            ent_row_new_centered = ent_row_new - ent_row_new.mean(dim=0, keepdim=True)

            rel_row_old = rel_old[rel_row_start:self.kg.snapshots[i].num_relations]
            rel_row_old_centered = rel_row_old - rel_row_old.mean(dim=0, keepdim=True)
            rel_row_new = self.relation_embedding[rel_row_start:self.kg.snapshots[i].num_relations]
            rel_row_new_centered = rel_row_new - rel_row_new.mean(dim=0, keepdim=True)
            
            ent_col_start = 0
            for j in range(self.args.snapshot):
                ent_col_old = x_old[ent_col_start:self.kg.snapshots[j].num_entities]
                ent_col_old_centered = ent_col_old - ent_col_old.mean(dim=0, keepdim=True)
                ent_col_new = x[ent_col_start:self.kg.snapshots[j].num_entities]
                ent_col_new_centered = ent_col_new - ent_col_new.mean(dim=0, keepdim=True)
                
                ent_ent_gram_old = torch.mm(ent_row_old_centered, ent_col_old_centered.t())
                ent_ent_gram_new = torch.mm(ent_row_new_centered, ent_col_new_centered.t())

                rel_ent_gram_old = torch.mm(rel_row_old_centered, ent_col_old_centered.t())
                rel_ent_gram_new = torch.mm(rel_row_new_centered, ent_col_new_centered.t())

                loss += F.cosine_embedding_loss(ent_ent_gram_old, ent_ent_gram_new, torch.ones(ent_ent_gram_old.shape[0]).to(self.args.gpu))
                loss += F.cosine_embedding_loss(rel_ent_gram_old, rel_ent_gram_new, torch.ones(rel_ent_gram_old.shape[0]).to(self.args.gpu))

                ent_col_start = self.kg.snapshots[j].num_entities
            ent_row_start = self.kg.snapshots[i].num_entities
            rel_row_start = self.kg.snapshots[i].num_relations

        return loss

    def cka_per_snapshot(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)

        loss = 0.0

        ent_row_start = 0
        ent_col_start = 0
        for i in range(self.args.snapshot):
            ent_row_old = x_old[ent_row_start:self.kg.snapshots[i].num_entities]
            ent_row_old_centered = ent_row_old - ent_row_old.mean(dim=0, keepdim=True)
            ent_row_new = x[ent_row_start:self.kg.snapshots[i].num_entities]
            ent_row_new_centered = ent_row_new - ent_row_new.mean(dim=0, keepdim=True)
            
            for j in range(i, self.args.snapshot):
                ent_col_old = x_old[ent_col_start:self.kg.snapshots[j].num_entities]
                ent_col_old_centered = ent_col_old - ent_col_old.mean(dim=0, keepdim=True)
                ent_col_new = x[ent_col_start:self.kg.snapshots[j].num_entities]
                ent_col_new_centered = ent_col_new - ent_col_new.mean(dim=0, keepdim=True)
                
                gram_old = torch.mm(ent_row_old_centered, ent_col_old_centered.t())
                gram_new = torch.mm(ent_row_new_centered, ent_col_new_centered.t())

                loss += F.cosine_embedding_loss(gram_old, gram_new, torch.ones(gram_old.shape[0]).to(self.args.gpu))

                ent_col_start = self.kg.snapshots[j].num_entities
            ent_row_start = self.kg.snapshots[i].num_entities
            ent_col_start = self.kg.snapshots[i].num_entities

        return loss

    def cka_per_snapshot2(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)

        loss = 0.0

        ent_row_start = 0
        for i in range(self.args.snapshot):
            ent_row_old = x_old[ent_row_start:self.kg.snapshots[i].num_entities]
            ent_row_old_centered = ent_row_old - ent_row_old.mean(dim=0, keepdim=True)
            ent_row_new = x[ent_row_start:self.kg.snapshots[i].num_entities]
            ent_row_new_centered = ent_row_new - ent_row_new.mean(dim=0, keepdim=True)
            
            ent_col_start = 0
            for j in range(self.args.snapshot):
                ent_col_old = x_old[ent_col_start:self.kg.snapshots[j].num_entities]
                ent_col_old_centered = ent_col_old - ent_col_old.mean(dim=0, keepdim=True)
                ent_col_new = x[ent_col_start:self.kg.snapshots[j].num_entities]
                ent_col_new_centered = ent_col_new - ent_col_new.mean(dim=0, keepdim=True)
                
                gram_old = torch.mm(ent_row_old_centered, ent_col_old_centered.t())
                gram_new = torch.mm(ent_row_new_centered, ent_col_new_centered.t())

                loss += F.cosine_embedding_loss(gram_old, gram_new, torch.ones(gram_old.shape[0]).to(self.args.gpu))

                ent_col_start = self.kg.snapshots[j].num_entities
            ent_row_start = self.kg.snapshots[i].num_entities

        return loss

    def cka_raw_entities(self, x):
        if len(self.raw_entities) == 0:
            return torch.tensor(0.0).to(self.args.gpu)

        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        
        x_new = x[:num_old_ent]
        raw = self.raw_entities.to(self.args.gpu)
        
        # # Center the features (columns)
        # x_old_centered = x_old - x_old.mean(dim=0, keepdim=True)
        # x_new_centered = x_new - x_new.mean(dim=0, keepdim=True)
        
        x_row_old = x_old[raw]
        x_row_new = x_new[raw]
        
        # Calculate Gram matrices where rows are raw_entities and columns are all old entities
        gram_old = torch.mm(x_row_old, x_old.t())
        gram_new = torch.mm(x_row_new, x_new.t())
        
        loss = F.cosine_embedding_loss(gram_old, gram_new, torch.ones(gram_old.shape[0]).to(self.args.gpu))

        return loss

    def cka_rel(self):
        rel_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)
        rel_new = self.relation_embedding

        loss = 0.0

        rel_row_start = 0
        for i in range(self.args.snapshot):
            rel_row_old = rel_old[rel_row_start:self.kg.snapshots[i].num_relations]
            rel_row_old_centered = rel_row_old - rel_row_old.mean(dim=0, keepdim=True)
            rel_row_new = rel_new[rel_row_start:self.kg.snapshots[i].num_relations]
            rel_row_new_centered = rel_row_new - rel_row_new.mean(dim=0, keepdim=True)

            rel_col_start = 0
            for j in range(self.args.snapshot):
                rel_col_old = rel_old[rel_col_start:self.kg.snapshots[j].num_relations]
                rel_col_old_centered = rel_col_old - rel_col_old.mean(dim=0, keepdim=True)
                rel_col_new = rel_new[rel_col_start:self.kg.snapshots[j].num_relations]
                rel_col_new_centered = rel_col_new - rel_col_new.mean(dim=0, keepdim=True)

                gram_old = torch.mm(rel_row_old_centered, rel_col_old_centered.t())
                gram_new = torch.mm(rel_row_new_centered, rel_col_new_centered.t())

                loss += F.cosine_embedding_loss(gram_old, gram_new, torch.ones(gram_old.shape[0]).to(self.args.gpu))

                rel_col_start = self.kg.snapshots[j].num_relations
            rel_row_start = self.kg.snapshots[i].num_relations

        return loss

    def cka_per_snapshot_total(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        rel_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)

        loss = 0.0

        ent_row_start = 0
        ent_col_start = 0
        rel_col_start = 0
        for i in range(self.args.snapshot):
            ent_row_old = x_old[ent_row_start:self.kg.snapshots[i].num_entities]
            ent_row_old_centered = ent_row_old - ent_row_old.mean(dim=0, keepdim=True)
            ent_row_new = x[ent_row_start:self.kg.snapshots[i].num_entities]
            ent_row_new_centered = ent_row_new - ent_row_new.mean(dim=0, keepdim=True)
            
            for j in range(i, self.args.snapshot):
                ent_col_old = x_old[ent_col_start:self.kg.snapshots[j].num_entities]
                ent_col_old_centered = ent_col_old - ent_col_old.mean(dim=0, keepdim=True)
                ent_col_new = x[ent_col_start:self.kg.snapshots[j].num_entities]
                ent_col_new_centered = ent_col_new - ent_col_new.mean(dim=0, keepdim=True)
                
                gram_old = torch.mm(ent_row_old_centered, ent_col_old_centered.t())
                gram_new = torch.mm(ent_row_new_centered, ent_col_new_centered.t())

                loss += F.cosine_embedding_loss(gram_old, gram_new, torch.ones(gram_old.shape[0]).to(self.args.gpu))

                rel_col_old = rel_old[rel_col_start:self.kg.snapshots[j].num_relations]
                rel_col_old_centered = rel_col_old - rel_col_old.mean(dim=0, keepdim=True)
                rel_col_new = self.relation_embedding[rel_col_start:self.kg.snapshots[j].num_relations]
                rel_col_new_centered = rel_col_new - rel_col_new.mean(dim=0, keepdim=True)

                rel_gram_old = torch.mm(ent_row_old_centered, rel_col_old_centered.t())
                rel_gram_new = torch.mm(ent_row_new_centered, rel_col_new_centered.t())

                loss += F.cosine_embedding_loss(rel_gram_old, rel_gram_new, torch.ones(rel_gram_old.shape[0]).to(self.args.gpu))

                ent_col_start = self.kg.snapshots[j].num_entities
                rel_col_start = self.kg.snapshots[j].num_relations
            ent_row_start = self.kg.snapshots[i].num_entities
            ent_col_start = self.kg.snapshots[i].num_entities
            rel_col_start = self.kg.snapshots[i].num_relations

        return loss

    # def cka_upper_distill_loss(self, x):
    #     x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
    #     num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        
    #     x_new = x[:num_old_ent]
        
    #     # Center the features (columns)
    #     x_old_centered = x_old - x_old.mean(dim=0, keepdim=True)
    #     x_new_centered = x_new - x_new.mean(dim=0, keepdim=True)
        
    #     # Calculate Gram matrices (Linear Kernel): K = X X^T
    #     gram_old = torch.mm(x_old_centered, x_old_centered.t()).view(-1)
    #     gram_new = torch.mm(x_new_centered, x_new_centered.t()).view(-1)
        
    #     # minimize ||gram_old - gram_new||_F^2
    #     # Using MSE is equivalent to (1/N^2) * ||gram_old - gram_new||_F^2
    #     # This matches the correlation structures (covariance) of the centered statistics.
    #     loss = F.mse_loss(gram_old, gram_new)
        
    #     return loss

    def cka_kl_divergence(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)

        loss = 0.0

        ent_row_start = 0
        for i in range(self.args.snapshot):
            ent_row_old = x_old[ent_row_start:self.kg.snapshots[i].num_entities]
            ent_row_old_centered = ent_row_old - ent_row_old.mean(dim=0, keepdim=True)
            ent_row_new = x[ent_row_start:self.kg.snapshots[i].num_entities]
            ent_row_new_centered = ent_row_new - ent_row_new.mean(dim=0, keepdim=True)
            
            ent_col_start = 0
            for j in range(self.args.snapshot):
                ent_col_old = x_old[ent_col_start:self.kg.snapshots[j].num_entities]
                ent_col_old_centered = ent_col_old - ent_col_old.mean(dim=0, keepdim=True)
                ent_col_new = x[ent_col_start:self.kg.snapshots[j].num_entities]
                ent_col_new_centered = ent_col_new - ent_col_new.mean(dim=0, keepdim=True)
                
                gram_old = torch.mm(ent_row_old_centered, ent_col_old_centered.t())
                gram_new = torch.mm(ent_row_new_centered, ent_col_new_centered.t())

                # gram_old_softmax = F.log_softmax(gram_old, dim=1)
                # gram_new_softmax = F.log_softmax(gram_new, dim=1)
                gram_old_softmax = F.softmax(gram_old, dim=1)
                gram_new_softmax = F.log_softmax(gram_new, dim=1)

                # loss += F.kl_div(gram_old_softmax, gram_new_softmax.exp(), reduction='batchmean')
                loss += F.kl_div(gram_new_softmax, gram_old_softmax, reduction='batchmean')

                ent_col_start = self.kg.snapshots[j].num_entities
            ent_row_start = self.kg.snapshots[i].num_entities

        return loss

    def cka_upper_distill_loss(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        
        x_new = x[:num_old_ent]
        
        # Center the features (columns)
        x_old_centered = x_old - x_old.mean(dim=0, keepdim=True)
        x_new_centered = x_new - x_new.mean(dim=0, keepdim=True)
        
        # Calculate Gram matrices (Linear Kernel): K = X X^T
        gram_old = torch.mm(x_old_centered, x_old_centered.t())
        gram_new = torch.mm(x_new_centered, x_new_centered.t())
        
        # Calculate expectations (means) of Gram matrix elements
        mean_gram_old = gram_old.mean()
        mean_gram_new = gram_new.mean()
        
        N = num_old_ent
        
        print(f'mean_gram_old: {mean_gram_old}')
        print(f'mean_gram_new: {mean_gram_new}')
        print(f'N: {N}')
        print(f'(-N * (mean_gram_old - mean_gram_new)**2 + 2): {(-N * (mean_gram_old - mean_gram_new)**2 + 2)}')

        # Equation: -N * (E[<X,X>] - E[<Y,Y>])^2 + 2
        loss = -N * (mean_gram_old - mean_gram_new)**2 + 2
        
        return loss

    def cossim_kl(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        
        x_new = x[:num_old_ent]

        x_old_norm = F.normalize(x_old, p=2, dim=1)
        x_new_norm = F.normalize(x_new, p=2, dim=1)

        loss = 0.0

        sim_old = torch.mm(x_old_norm, x_old_norm.t())
        sim_new = torch.mm(x_new_norm, x_new_norm.t())

        sim_old = sim_old / self.args.cossim_kl_temperature
        sim_new = sim_new / self.args.cossim_kl_temperature

        sim_old_softmax = F.softmax(sim_old, dim=1)
        sim_new_log_softmax = F.log_softmax(sim_new, dim=1)
        
        loss = F.kl_div(sim_new_log_softmax, sim_old_softmax, reduction='batchmean')
            
        return loss

    def query_cossim_kl_loss(self, x, head, rel, tail):
        chunk_size = self.args.batch_size
        # The predict() call materialises a (num_queries, num_entities, emb_dim)
        # tensor even under no_grad(), so we use a smaller chunk size here to
        # avoid OOM.  Override with --distill_chunk_size N if needed.
        # distill_chunk_size = getattr(self.args, 'distill_chunk_size', 32)

        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        num_old_rel = self.kg.snapshots[self.args.snapshot - 1].num_relations

        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        rel_emb_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)

        if self.args.prev_train_logit:
            prev_train_data = build_facts(self.kg.snapshots[self.args.snapshot - 1].train_new)
            head = prev_train_data[:, 0]
            rel = prev_train_data[:, 1]
        elif self.args.augment_train_logit:
            if self.args.augment_fixed:
                aug_train_data = self.fixed_aug_data
            elif self.args.augment_train_logit == 'pseudo':
                if self.args.augment_method == 1:
                    aug_train_data = build_augmented_facts(self.kg, int(len(self.kg.snapshots[self.args.snapshot - 1].train_new) * self.args.augment_ratio))
                else:  # augment_method == 2
                    aug_train_data = build_augmented_facts2(self.kg, int(len(self.kg.snapshots[self.args.snapshot - 1].train_new) * self.args.augment_ratio))
            else:
                if self.args.augment_method == 1:
                    aug_train_data = build_augmented_facts(self.kg, int(self.args.augment_num), teacher=self)
                else:  # augment_method == 2
                    aug_train_data = build_augmented_facts2(self.kg, int(self.args.augment_num), teacher=self)

            if getattr(self.args, 'filter_logit_data', False):
                curr_train_data = self.kg.snapshots[self.args.snapshot].train_new
                if isinstance(curr_train_data, list):
                    curr_train_data = np.array(curr_train_data)
                elif torch.is_tensor(curr_train_data):
                    curr_train_data = curr_train_data.cpu().numpy()
                
                num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
                new_ent_mask = curr_train_data[:, 2] >= num_old_ent
                filtered_pairs = curr_train_data[new_ent_mask][:, :2]
                filtered_pairs_set = set(map(tuple, filtered_pairs.tolist()))
                
                if torch.is_tensor(aug_train_data):
                    aug_pairs = aug_train_data[:, :2].cpu().numpy()
                    mask = torch.tensor([tuple(p) not in filtered_pairs_set for p in aug_pairs], dtype=torch.bool, device=aug_train_data.device)
                else:
                    aug_pairs = np.array(aug_train_data)[:, :2]
                    mask = np.array([tuple(p) not in filtered_pairs_set for p in aug_pairs])
                
                aug_train_data = aug_train_data[mask]

            head = aug_train_data[:, 0]
            rel = aug_train_data[:, 1]
        elif self.args.use_memory_replay:
            mem_train_data = self.memory_replay_data
            head = mem_train_data[:, 0]
            rel = mem_train_data[:, 1]
        elif self.args.use_custom_data:
            head = self.custom_data[:, 0]
            rel = self.custom_data[:, 1]
        elif self.args.uniform_sample:
            head = self.uniform_sample_data[:, 0]
            rel = self.uniform_sample_data[:, 1]
        if self.args.unique:
            unique_head_rel = torch.unique(torch.stack([head, rel], dim=1), dim=0)
            head = unique_head_rel[:, 0]
            rel = unique_head_rel[:, 1]
        
        loss = 0.0

        for i in range(0, len(head), chunk_size):
            # Filter out entities/relations that didn't exist in the previous snapshot
            mask = (head[i:i+chunk_size] < num_old_ent) & (rel[i:i+chunk_size] < num_old_rel) # tail에 대해서는 계산하지 않음, 어차피 평가할 때 head, rel로만 할 것
            
            if not mask.any():
                continue

            head_chunk = head[i:i+chunk_size][mask]
            rel_chunk = rel[i:i+chunk_size][mask]

            old_query_emb = x_old[head_chunk] * rel_emb_old[rel_chunk]
            old_tail_emb = x_old[:num_old_ent]

            new_query_emb = x[head_chunk] * self.relation_embedding[rel_chunk]
            new_tail_emb = x[:num_old_ent]

            old_query_norm = F.normalize(old_query_emb, p=2, dim=1)
            old_tail_norm = F.normalize(old_tail_emb, p=2, dim=1)

            new_query_norm = F.normalize(new_query_emb, p=2, dim=1)
            new_tail_norm = F.normalize(new_tail_emb, p=2, dim=1)

            old_sim = torch.mm(old_query_norm, old_tail_norm.t())
            new_sim = torch.mm(new_query_norm, new_tail_norm.t())

            old_sim = old_sim / self.args.cossim_kl_temperature
            new_sim = new_sim / self.args.cossim_kl_temperature

            old_sim_softmax = F.softmax(old_sim, dim=1)
            new_sim_log_softmax = F.log_softmax(new_sim, dim=1)

            loss += F.kl_div(new_sim_log_softmax, old_sim_softmax, reduction='sum')
        
        return loss / len(head)

    def true_cossim_loss(self, x):
        chunk_size = self.args.batch_size
    
        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        num_old_rel = self.kg.snapshots[self.args.snapshot - 1].num_relations

        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        rel_emb_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)

        prev_train = build_facts(self.kg.snapshots[self.args.snapshot - 1].train_new)
        head = prev_train[:, 0]
        rel = prev_train[:, 1]

        loss = 0.0

        for i in range(0, len(head), chunk_size):
            head_chunk = head[i:i+chunk_size]
            rel_chunk = rel[i:i+chunk_size]

            old_query_emb = x_old[head_chunk] * rel_emb_old[rel_chunk]
            old_tail_emb = x_old[:num_old_ent]

            new_query_emb = x[head_chunk] * self.relation_embedding[rel_chunk]
            new_tail_emb = x[:num_old_ent]

            old_query_norm = F.normalize(old_query_emb, p=2, dim=1)
            old_tail_norm = F.normalize(old_tail_emb, p=2, dim=1)

            new_query_norm = F.normalize(new_query_emb, p=2, dim=1)
            new_tail_norm = F.normalize(new_tail_emb, p=2, dim=1)

            old_sim = torch.mm(old_query_norm, old_tail_norm.t())
            new_sim = torch.mm(new_query_norm, new_tail_norm.t())

            loss += F.mse_loss(new_sim, old_sim)
        
        return loss / len(head)
        
    def cossim_cka_loss(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        
        x_new = x[:num_old_ent]
        
        # Center the features (columns)
        x_old_normalized = F.normalize(x_old, p=2, dim=1)
        x_new_normalized = F.normalize(x_new, p=2, dim=1)
        
        # Calculate Gram matrices (Linear Kernel): K = X X^T
        gram_old = torch.mm(x_old_normalized, x_old_normalized.t())
        gram_new = torch.mm(x_new_normalized, x_new_normalized.t())
        
        loss = F.mse_loss(gram_old, gram_new)

        return loss

    def cossim_cka_raw_loss(self, x):
        if len(self.raw_entities) == 0:
            return torch.tensor(0.0).to(self.args.gpu)

        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        
        x_new = x[:num_old_ent]
        raw = self.raw_entities.to(self.args.gpu)
        
        # Center the features (columns)
        x_old_normalized = F.normalize(x_old, p=2, dim=1)
        x_new_normalized = F.normalize(x_new, p=2, dim=1)
        
        # Calculate Gram matrices where rows are raw_entities and columns are all old entities
        gram_old = torch.mm(x_old_normalized[raw], x_old_normalized.t())
        gram_new = torch.mm(x_new_normalized[raw], x_new_normalized.t())
        
        loss = F.mse_loss(gram_old, gram_new)

        return loss
    
    def cossim_cka_abs_pres_loss(self, x):
        if len(self.raw_entities) == 0:
            return torch.tensor(0.0).to(self.args.gpu)

        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
        
        x_new = x[:num_old_ent]
        absent = self.raw_entities.to(self.args.gpu)
        present = torch.tensor([i for i in range(num_old_ent) if i not in absent], device=x.device)
        
        # Center the features (columns)
        x_old_normalized = F.normalize(x_old, p=2, dim=1)
        x_new_normalized = F.normalize(x_new, p=2, dim=1)
        
        # Calculate Gram matrices where rows are raw_entities and columns are present entities from previous snapshot
        gram_old = torch.mm(x_old_normalized[absent], x_old_normalized[present].t())
        gram_new = torch.mm(x_new_normalized[absent], x_new_normalized[present].t())
        
        # loss = F.mse_loss(gram_old, gram_new)
        loss = F.cosine_embedding_loss(gram_old, gram_new, torch.ones(gram_old.shape[0]).to(self.args.gpu))

        return loss

    def x_cossim_loss(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)

        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities

        ent_loss = F.cosine_embedding_loss(x[:num_old_ent], x_old, torch.ones(x_old.shape[0]).to(self.args.gpu))
        
        return ent_loss
    
    def x_mag_loss(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)

        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities

        old_mag = torch.norm(x_old[:num_old_ent], p=2, dim=1)
        new_mag = torch.norm(x[:num_old_ent], p=2, dim=1)

        mag_diff = old_mag - new_mag
        mag_loss = F.relu(mag_diff).mean()
        
        return mag_loss

    def ent_distill_loss(self):
        ent_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_ent_emb').to(self.args.gpu)

        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities

        ent_loss = F.cosine_embedding_loss(self.entity_embedding.weight[:num_old_ent], ent_old, torch.ones(ent_old.shape[0]).to(self.args.gpu))
        ent_loss += F.mse_loss(self.entity_embedding.weight[:num_old_ent], ent_old)

        return ent_loss

    def x_mse_loss(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)

        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities

        ent_loss = F.mse_loss(x[:num_old_ent], x_old)
        return ent_loss

    def x_mse_selective_loss(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)

        if len(self.raw_entities) == 0:
            return torch.tensor(0.0, device=x.device)

        raw = self.raw_entities.to(x.device)
        ent_loss = F.mse_loss(x[raw], x_old[raw])
        return ent_loss

    def x_norm_mse_loss(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)

        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities

        x_old_norm = F.normalize(x_old, p=2, dim=1)
        x_norm = F.normalize(x[:num_old_ent], p=2, dim=1)

        ent_loss = F.mse_loss(x_norm, x_old_norm)
        return ent_loss

    def x_to_ent_cossim(self):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)

        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities

        # x_to_ent_loss = F.mse_loss(self.entity_embedding.weight[:num_old_ent], x_old)
        x_to_ent_loss = F.cosine_embedding_loss(self.entity_embedding.weight[:num_old_ent], x_old, torch.ones(x_old.shape[0]).to(self.args.gpu))
        
        return x_to_ent_loss

    def x_to_ent_mse(self):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)

        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities

        x_to_ent_loss = F.mse_loss(self.entity_embedding.weight[:num_old_ent], x_old)
        
        return x_to_ent_loss

    def x_huber_loss(self, x):
        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)

        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities

        loss = torch.nn.HuberLoss()(x[:num_old_ent], x_old)
        return loss

    def rel_mse_loss(self):
        rel_emb_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)

        num_old_rel = self.kg.snapshots[self.args.snapshot - 1].num_relations

        rel_loss = F.mse_loss(self.relation_embedding[:num_old_rel], rel_emb_old)
        return rel_loss

    def rel_cossim_loss(self):
        rel_emb_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)

        num_old_rel = self.kg.snapshots[self.args.snapshot - 1].num_relations

        rel_loss = F.cosine_embedding_loss(self.relation_embedding[:num_old_rel], rel_emb_old, torch.ones(rel_emb_old.shape[0]).to(self.args.gpu))
        
        return rel_loss

    def rel_huber_loss(self):
        rel_emb_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)

        num_old_rel = self.kg.snapshots[self.args.snapshot - 1].num_relations

        loss = torch.nn.HuberLoss()(self.relation_embedding[:num_old_rel], rel_emb_old)
        return loss

    def geometry_distill_loss(self, x):
        return self.x_cossim_loss(x) + self.rel_mse_loss()

    def dualview_distill_loss(self, x):
        # return self.x_cossim_loss(x) + self.x_mag_loss(x) + self.rel_cossim_loss()
        return self.x_cossim_loss(x) + self.x_mag_loss(x) + self.rel_mse_loss()

    def anchor_loss(self):
        ent_emb_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_ent_emb').to(self.args.gpu)

        num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities

        anchor_loss = F.cosine_embedding_loss(self.entity_embedding.weight[:num_old_ent], ent_emb_old, torch.ones(ent_emb_old.shape[0]).to(self.args.gpu))
        return anchor_loss

    def old_prototype_loss(self, x, head, rel):
        prototypes_path = f"/NAS/seungwon/MyRGCN_CL/pickle_files/prototypes/{self.args.snapshot - 1}.pkl"
        with open(prototypes_path, 'rb') as f:
            prototypes = pickle.load(f)

        mask = (head < self.kg.snapshots[self.args.snapshot - 1].num_entities) & (rel < self.kg.snapshots[self.args.snapshot - 1].num_relations)
        indices = torch.nonzero(mask, as_tuple=True)[0]

        head_emb = x[head[indices]]
        rel_emb = self.relation_embedding[rel[indices]]

        prod = head_emb * rel_emb
        
        proto_list = [torch.as_tensor(prototypes[r.item()]) for r in rel[indices]]
        proto_tensor = torch.stack(proto_list).to(self.args.gpu)

        # loss = F.mse_loss(prod, proto_tensor)
        loss = F.cosine_embedding_loss(prod, proto_tensor, torch.ones(prod.shape[0]).to(self.args.gpu))
        return loss
    
    def prototype_distill_loss(self, x, head, rel):
        prototype_embedding = torch.zeros(self.kg.snapshots[self.args.snapshot].num_relations, self.args.emb_dim).to(self.args.gpu)
        for r in range(self.kg.snapshots[self.args.snapshot].num_relations):
            prototype_embedding[r] = x[self.prototype_list[r]].mean(dim=0)
        
        # head_emb = x[head]
        # rel_prototypes = prototype_embedding[rel]

        # target = torch.ones(head.size(0)).to(self.args.gpu)
        # loss = F.cosine_embedding_loss(head_emb, rel_prototypes, target)

        mask = (head < self.kg.snapshots[self.args.snapshot - 1].num_entities) & (rel < self.kg.snapshots[self.args.snapshot - 1].num_relations)
        indices = torch.nonzero(mask, as_tuple=True)[0]

        proto_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_prototype_embedding').to(self.args.gpu)
        
        old_rel = torch.unique(rel[indices]) # 현재 snapshot의 training data에 등장하는 old relation들
        
        distill_loss = F.cosine_embedding_loss(proto_old[old_rel], prototype_embedding[old_rel], torch.ones(old_rel.shape[0]).to(self.args.gpu))
            
        return distill_loss


    def local_distill_loss(self):
        local_neighborhood_path = f"/NAS/seungwon/MyRGCN_CL/pickle_files/local_neighborhood/{self.args.snapshot - 1}.pkl"
        with open(local_neighborhood_path, 'rb') as f:
            old_neigh_emb = pickle.load(f)

        ent_emb_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_entity_embedding_weight').to(self.args.gpu)
        old_ent_num = self.kg.snapshots[self.args.snapshot - 1].num_entities

        new_neigh_emb = []
        no_neigh = []
        for u in range(old_ent_num):
            neighbors = self.neighbors[u]
            if len(neighbors) == 0 or torch.isnan(old_neigh_emb[u]).any():
                no_neigh.append(u)
                continue
            new_neigh_emb.append(torch.mean(self.entity_embedding.weight[neighbors], dim=0))
    
        new_neigh_emb = torch.stack(new_neigh_emb)
        mask = torch.ones(old_ent_num, dtype=torch.bool).to(self.args.gpu)
        mask[no_neigh] = False

        old_sim = F.cosine_similarity(ent_emb_old[mask], old_neigh_emb[mask], dim=1)
        new_sim = F.cosine_similarity(self.entity_embedding.weight[:old_ent_num][mask], new_neigh_emb, dim=1)

        loss = F.mse_loss(old_sim, new_sim)
        return loss

    def ent_rel_cor_loss(self, x, sample_edge_index, sample_edge_type):
        # Extract head and tail indices
        head = sample_edge_index[0]
        tail = sample_edge_index[1]
        rel = sample_edge_type

        # Stack pairs: (head, rel) and (tail, rel)
        head_rel_pairs = torch.stack([head, rel], dim=1)
        tail_rel_pairs = torch.stack([tail, rel], dim=1)

        # Combine all pairs and find unique ones
        all_pairs = torch.cat([head_rel_pairs, tail_rel_pairs], dim=0)
        unique_pairs = torch.unique(all_pairs, dim=0)

        # Retrieve embeddings
        ent_indices = unique_pairs[:, 0]
        rel_indices = unique_pairs[:, 1]

        ent_emb = x[ent_indices]
        rel_emb = self.relation_embedding[rel_indices]

        loss = F.cosine_embedding_loss(ent_emb, rel_emb, torch.ones(ent_emb.shape[0]).to(self.args.gpu))

        return loss

    def compute_mmd_single(self, x, y, sigma=1.0):
        """
        Computes MMD for a single pair of distributions (1D).
        x: (N,)
        y: (M,)
        Uses chunked computation to avoid memory overflow.
        """
        # Ensure 2D (N, 1) for distance calculation
        x = x.unsqueeze(1)
        y = y.unsqueeze(1)
        
        # Downsample if inputs are too large to avoid OOM
        max_size = 1000
        if x.size(0) > max_size:
            idx = torch.randperm(x.size(0))[:max_size]
            x = x[idx]
        if y.size(0) > max_size:
            idx = torch.randperm(y.size(0))[:max_size]
            y = y[idx]
        
        def get_kernel_sum_chunked(a, b, sigma, chunk_size=256):
            """Compute kernel mean with chunking to avoid OOM"""
            kernel_sum = 0.0
            count = 0
            
            # Process in chunks to avoid creating huge distance matrices
            for i in range(0, a.size(0), chunk_size):
                a_chunk = a[i:i+chunk_size]  # (chunk_size, 1)
                
                a_sq_chunk = torch.sum(a_chunk**2, dim=1).unsqueeze(1)  # (chunk_size, 1)
                b_sq = torch.sum(b**2, dim=1).unsqueeze(0)               # (1, M)
                ab_chunk = torch.matmul(a_chunk, b.t())                  # (chunk_size, M)
                
                # Compute distances for this chunk
                dist_sq = a_sq_chunk + b_sq - 2 * ab_chunk
                dist_sq = torch.clamp(dist_sq, min=0.0)
                
                # Compute kernel for this chunk
                kernel_chunk = torch.exp(-dist_sq / (2 * sigma**2))
                kernel_sum += kernel_chunk.sum().item()
                count += kernel_chunk.numel()
                
                # Clean up intermediate tensors
                del a_chunk, a_sq_chunk, ab_chunk, dist_sq, kernel_chunk
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            
            return kernel_sum / max(count, 1)

        # MMD^2 = E[k(x,x)] + E[k(y,y)] - 2*E[k(x,y)]
        k_xx = get_kernel_sum_chunked(x, x, sigma)
        k_yy = get_kernel_sum_chunked(y, y, sigma)
        k_xy = get_kernel_sum_chunked(x, y, sigma)
        
        return k_xx + k_yy - 2 * k_xy

    def mmd_loss(self, x, y, sigma=1.0):
        """
        x: (B, N)
        y: (B, M)
        Compute MMD loss with careful memory management
        """
        batch_size = x.size(0)
        total_mmd = 0.0
        
        # Process each batch element one by one to save VRAM
        for i in range(batch_size):
            try:
                mmd_val = self.compute_mmd_single(x[i], y[i], sigma)
                total_mmd += mmd_val
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    # If OOM occurs, skip this batch element and warn
                    import logging
                    logging.warning(f"OOM during MMD computation for batch {i}, skipping this element")
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    continue
                else:
                    raise
            
        return total_mmd

    def moment_loss(self, student_scores, teacher_scores):
        student_mean = student_scores.mean(dim=1)
        student_std = student_scores.std(dim=1)
        teacher_mean = teacher_scores.mean(dim=1)
        teacher_std = teacher_scores.std(dim=1)

        # mean_loss = F.mse_loss(student_mean, teacher_mean, reduction='sum')
        # std_loss = F.mse_loss(student_std, teacher_std, reduction='sum')
        mean_loss = F.normalize(student_mean - teacher_mean, dim=0, p=1).sum()
        std_loss = F.normalize(student_std - teacher_std, dim=0, p=1).sum()

        return mean_loss + std_loss

    def distill_loss_test(self):
        # Retrieve training triples from the previous snapshot
        prev_train_triples = self.kg.snapshots[self.args.snapshot - 1].train_new
        # Convert to tensor and move to GPU
        prev_train_triples = torch.tensor(prev_train_triples).long().to(self.args.gpu)
        
        head = prev_train_triples[:, 0]
        rel = prev_train_triples[:, 1]
        tail = prev_train_triples[:, 2]

        x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)

        x_curr_partial = 0.5 * self.forward_with_embedding(self.entity_embedding.weight, 
                                                         self.kg.snapshots[self.args.snapshot].edge_index, 
                                                         self.kg.snapshots[self.args.snapshot].edge_type)
        
        head_emb_old = x_old[head]
        rel_emb_curr = self.relation_embedding[rel]
        tail_emb_new_partial = x_curr_partial[tail]
        
        score_val = torch.sum(head_emb_old * rel_emb_curr * tail_emb_new_partial, dim=1)
        
        loss_val = F.relu(-score_val).mean()
        
        return loss_val


    def loss(self, x, head, rel, tail, label, sample_edge_index, sample_edge_type):
        if self.args.snapshot > 0 and self.args.cl == 'distill':
            total_loss = 0

            ori_loss = super().loss(x, head, rel, tail, label, sample_edge_index, sample_edge_type)
            total_loss += ori_loss

            log_msg = f"ori_loss: {ori_loss.item():.4f}"

            for name, weight, func in self.distill_losses:
                if name in ['logit', 'logit2', 'logit3', 'query_cossim_kl']:
                    l = func(x, head, rel, tail)
                elif name == 'prototype':
                    l = func(x, head, rel)
                elif name in ['cos', 'geometry', 'dualview', 'x_mse', 'x_mse_selective', 'x_norm_mse', 'x_huber', 'cka', 
                                'cka_cossim', 'cka_ent_rel', 'cka_total', 'cka_total2', 'cka_per_snapshot', 'cka_per_snapshot2', 
                                'cka_kl_divergence', 'cka_raw_entities', 'cossim_cka_abs_pres',
                                'cka_per_snapshot_total', 'cka_upper', 'x_cossim', 'x_mag', 'cossim_kl', 'cossim_cka', 'cossim_cka_raw', 'true_cossim']:
                    l = func(x)
                else: # local, anchor, ent, rel_cossim, rel_mag
                    l = func()
                
                weighted_loss = weight * l
                total_loss += weighted_loss
                log_msg += f", {name}_loss: {weighted_loss.item():.4f}"

            if self.args.epoch % 10 == 0: 
                print(log_msg)

            return total_loss
        else:
            loss = super().loss(x, head, rel, tail, label, sample_edge_index, sample_edge_type)
            if self.args.train_ent_rel_cor:
                loss += self.ent_rel_cor_loss(x, sample_edge_index, sample_edge_type) * 0.1
            return loss
    
    #=========== Continual Learning ===========#
    
    def store_old_parameters(self):
        if 'prototype' in self.active_losses:
            # Calculate x for prototype embedding
            edge_index = self.kg.snapshots[self.args.snapshot].edge_index
            edge_type = self.kg.snapshots[self.args.snapshot].edge_type
            x = self.forward(edge_index, edge_type)

            # Calculate prototype embedding
            prototype_embedding = torch.zeros(self.kg.snapshots[self.args.snapshot].num_relations, self.args.emb_dim).to(self.args.gpu)
            for r in range(self.kg.snapshots[self.args.snapshot].num_relations):
                if hasattr(self, 'prototype_list') and self.prototype_list is not None and len(self.prototype_list[r]) > 0:
                    prototype_embedding[r] = x[self.prototype_list[r]].mean(dim=0)

            # Save prototype embedding
            self.register_buffer(f'old_data_{self.args.snapshot}_prototype_embedding', prototype_embedding.clone().detach())

        edge_index, edge_type = self.kg.snapshots[self.args.snapshot].edge_index, self.kg.snapshots[self.args.snapshot].edge_type

        x_old = self.forward(edge_index, edge_type)
        ent_emb_old = self.entity_embedding.weight
        rel_emb_old = self.relation_embedding

        for name, param in self.named_parameters():
            name = name.replace('.', '_')
            if param.requires_grad:
                if name == 'entity_embedding_weight':
                    self.register_buffer(f'old_data_{self.args.snapshot}_ent_emb', ent_emb_old.data.clone().detach())
                    continue
                if name == 'relation_embedding':
                    self.register_buffer(f'old_data_{self.args.snapshot}_rel_emb', rel_emb_old.data.clone().detach())
                    continue
                # value = param.data
                # self.register_buffer('old_data_{}_{}'.format(self.args.snapshot, name), value.clone().detach())
        self.register_buffer(f'old_data_{self.args.snapshot}_x', x_old.data.clone().detach())

    def get_masked_entities(self):
        old_ent = set(self.kg.snapshots[self.args.snapshot - 1].new_entities)
        new_ent = set(self.kg.snapshots[self.args.snapshot].new_entities).difference(set(self.kg.snapshots[self.args.snapshot-1].new_entities))
        untouched_new = copy.deepcopy(new_ent)
        for (h, r, t) in self.kg.snapshots[self.args.snapshot].train_new:
            if (h in new_ent and t in old_ent) or (t in new_ent and h in old_ent):
                if h in new_ent and h in untouched_new:
                    untouched_new.remove(h)
                if t in new_ent and t in untouched_new:
                    untouched_new.remove(t)
        untouched_new = torch.tensor(list(untouched_new)).to(self.args.gpu)
        
        return untouched_new

    def freeze(self):
        if self.args.use_freeze_epoch and self.args.snapshot > 0:
            if not self.hook_handles:
                prev_ent_num = self.kg.snapshots[self.args.snapshot - 1].num_entities
                prev_rel_num = self.kg.snapshots[self.args.snapshot - 1].num_relations
                
                def get_mask_hook(limit):
                    def hook(grad):
                        new_grad = grad.clone()
                        new_grad[:limit] = 0
                        return new_grad
                    return hook

                if self.freeze_entities:
                    h1 = self.entity_embedding.weight.register_hook(get_mask_hook(prev_ent_num))
                    self.hook_handles.append(h1)
                    self.args.logger.info(f"Freeze old entities ({prev_ent_num})")
                if self.freeze_relations:
                    h2 = self.relation_embedding.register_hook(get_mask_hook(prev_rel_num))
                    self.hook_handles.append(h2)
                    self.args.logger.info(f"Freeze old relations ({prev_rel_num})")
                if self.freeze_rgcn:
                    prev_rel_conv_num = self.kg.snapshots[self.args.snapshot - 1].num_relations
                    if not self.args.inverse:
                        prev_rel_conv_num *= 2
                    
                    for conv in self.convs:
                        h_w = conv.weight.register_hook(get_mask_hook(prev_rel_conv_num))
                        h_b = conv.bias.register_hook(get_mask_hook(conv.bias.shape[0]))
                        self.hook_handles.extend([h_w, h_b])
                        if self.args.self_loop:
                            h_r = conv.root.register_hook(get_mask_hook(conv.root.shape[0]))
                            self.hook_handles.append(h_r)
                    self.args.logger.info(f"Freeze old RGCN params ({prev_rel_conv_num})")

                
    def unfreeze(self):
        if self.hook_handles:
            for h in self.hook_handles: 
                h.remove()
            self.hook_handles = []
            self.args.logger.info('Unfreeze parameters')
            
    def ema(self):
        if self.args.use_ema and self.args.snapshot > 0 and self.args.epoch >= self.args.ema_start:
            if self.args.epoch == self.args.ema_start:
                self.args.logger.info("Start EMA for Teacher model")
            x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
            rel_emb_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_rel_emb').to(self.args.gpu)

            prev_ent_num = self.kg.snapshots[self.args.snapshot - 1].num_entities
            prev_rel_num = self.kg.snapshots[self.args.snapshot - 1].num_relations

            x_new = self.args.ema * x_old + (1 - self.args.ema) * self.entity_embedding.weight.data[:prev_ent_num]
            rel_emb_new = self.args.ema * rel_emb_old + (1 - self.args.ema) * self.relation_embedding.data[:prev_rel_num]

            x_old.copy_(x_new)
            rel_emb_old.copy_(rel_emb_new)

    def save_prototype(self):
        x = self.forward_with_embedding(self.entity_embedding.weight, self.kg.snapshots[self.args.snapshot].edge_index, self.kg.snapshots[self.args.snapshot].edge_type)

        prototypes = dict()

        train_triples = self.kg.snapshots[self.args.snapshot].train_new
        for rel in range(0, self.kg.snapshots[self.args.snapshot].num_relations, 2):
            head = train_triples[train_triples[:, 1] == rel, 0]
            head = torch.from_numpy(head).to(self.args.gpu)
            tail = train_triples[train_triples[:, 1] == rel, 2]
            tail = torch.from_numpy(tail).to(self.args.gpu)
            head_emb = x[head] # (relation-specific heads, emb_dim)
            tail_emb = x[tail] # (relation-specific tails, emb_dim)
            rel_emb = self.relation_embedding[rel] # (emb_dim)
            inv_rel_emb = self.relation_embedding[rel + 1] # (emb_dim)

            prototypes[rel] = torch.mean(head_emb * rel_emb, dim=0)
            prototypes[rel + 1] = torch.mean(tail_emb * inv_rel_emb, dim=0)
        
        save_path = f"/NAS/seungwon/MyRGCN_CL/pickle_files/prototypes/{self.args.snapshot}.pkl"
        with open(save_path, 'wb') as f:
            pickle.dump(prototypes, f)
        
        self.args.logger.info(f"Saved prototypes to {save_path}")

    def save_local_neighborhood(self):
        neigh_embs = []
        for u in range(self.kg.snapshots[self.args.snapshot].num_entities):
            neigh_emb = torch.mean(self.entity_embedding.weight[self.neighbors[u]], dim=0)
            neigh_embs.append(neigh_emb)
        
        neigh_embs = torch.stack(neigh_embs)
        save_path = f"/NAS/seungwon/MyRGCN_CL/pickle_files/local_neighborhood/{self.args.snapshot}.pkl"
        with open(save_path, 'wb') as f:
            pickle.dump(neigh_embs, f)
        
        self.args.logger.info(f"Saved local neighborhood to {save_path}")

    def is_snapshot_entity(self, ent_id, ss_id):
        for i in range(ss_id):
            if ent_id < self.kg.snapshots[i].num_entities:
                return i
        return 0

    def is_snapshot_relation(self, rel_id, ss_id):
        for i in range(ss_id):
            if rel_id < self.kg.snapshots[i].num_relations:
                return i
        return 0