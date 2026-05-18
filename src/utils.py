import torch
import numpy as np

import os
import math
from tqdm import tqdm
import numpy as np

from src.parse_args import args

import random
from torch.nn.init import xavier_normal_, xavier_uniform_
from torch.nn import Parameter
import torch.nn.functional as F

import pickle


def load_fact(path):
    '''
    Load (sub, rel, obj) from file 'path'.
    :param path: xxx.txt
    :return: fact list: [(s, r, o)]
    '''
    facts = []
    with open(path, 'r') as f:
        for line in f:
            line = line.split()
            s, r, o = line[0], line[1], line[2]
            facts.append((s, r, o))
    return facts

def build_facts(facts):
    '''
    build training data for each snapshots
    :return: training data
    '''
    facts_with_inverse = []
    '''for LKGE and other baselines'''
    for h, r, t in facts:
        facts_with_inverse.append((h, r, t))
        if args.inverse:
            facts_with_inverse.append((t, r+1, h))
    facts_with_inverse = torch.LongTensor(facts_with_inverse).to(args.gpu)
    return facts_with_inverse

def build_edge_index(s, o):
    '''build edge_index using subject and object entity'''
    index = [s + o, o + s]
    return torch.LongTensor(index)

def build_augmented_facts(kg, size, teacher=None):
    num_old_ent = kg.snapshots[args.snapshot - 1].num_entities
    num_old_rel = kg.snapshots[args.snapshot - 1].num_relations
    
    # print(f'args.valid: {args.valid}')
    # print(f'args.snapshot_test: {args.snapshot_test}')

    if not teacher:
        heads = torch.randint(0, num_old_ent, (size,))
        # rels = torch.randint(0, num_old_rel, (size,))
        rels = torch.randint(0, (num_old_rel + 1) // 2, (size,)) * 2

        facts = torch.stack([heads, rels], dim=1).to(args.gpu)
        return facts
    else:
        sample_num = 0
        augmented_facts = []
        
        x_old = teacher.get_buffer(f'old_data_{args.snapshot - 1}_x').to(args.gpu)
        rel_emb_old = teacher.get_buffer(f'old_data_{args.snapshot - 1}_rel_emb').to(args.gpu)
        
        if args.augment_train_logit == 'relation_aug':
            with torch.no_grad():
                curr_train_data = torch.LongTensor(kg.snapshots[args.snapshot].train_new).to(args.gpu)
                heads = curr_train_data[:, 0]
                rels = curr_train_data[:, 1]
                hr_pairs = torch.stack([heads, rels], dim=1)
                unique_hr = torch.unique(hr_pairs, dim=0)

                indices = torch.randperm(unique_hr.size(0))
                unique_hr = unique_hr[indices]

                student_rels = teacher.relation_embedding[unique_hr[:, 1]]
                valid_rel_indices = torch.arange(0, num_old_rel, 2, device=args.gpu)
                teacher_valid_rels = rel_emb_old[valid_rel_indices]

                student_rels_norm = F.normalize(student_rels, p=2, dim=1)
                teacher_valid_rels_norm = F.normalize(teacher_valid_rels, p=2, dim=1)
                sim = torch.mm(student_rels_norm, teacher_valid_rels_norm.t())

                k = 3
                _, best_match_indices = sim.topk(k, dim=1)
                best_rels = valid_rel_indices[best_match_indices] # shape: (num_unique_hr, k)

                augmented_facts_list = []
                for i in range(k):
                    k_facts = torch.stack([unique_hr[:, 0], best_rels[:, i]], dim=1)
                    augmented_facts_list.append(k_facts)
                    
                    # Add inverses as well 
                    k_facts_inv = torch.stack([unique_hr[:, 0], best_rels[:, i] + 1], dim=1)
                    augmented_facts_list.append(k_facts_inv)
                
                augmented_facts = torch.cat(augmented_facts_list, dim=0)

            print(f'generated {len(augmented_facts)} augmented facts from relation_aug')
            return augmented_facts.to(args.gpu)

        if args.augment_train_logit == 'conf_logit_per_snapshot':
            print('sampling head entity per snapshot')
            # Initialize facts collection list
            all_facts = []
            
            # Loop over past snapshots: if currently at 3, this loops over 0, 1, and 2
            for i in range(args.snapshot):
                start_ent = 0 if i == 0 else kg.snapshots[i - 1].num_entities
                end_ent = kg.snapshots[i].num_entities
                
                # Split the sample size among snapshots
                target_size = size // args.snapshot
                if i == args.snapshot - 1:
                    target_size = size - target_size * i
                
                cnt = 0
                sample_num = 0
                augmented_facts = []
                unrepresented_heads = torch.arange(start_ent, end_ent, device=args.gpu)

                while True:
                    if args.force_coverage:
                        if len(unrepresented_heads) == 0:
                            break
                    else:
                        if sample_num >= target_size: 
                            break
                    if cnt >= args.max_iter:
                        print(f"Warning: Reached maximum iterations ({args.max_iter}) during augment sampling.")
                        break

                    cnt += 1
                    if args.force_coverage and len(unrepresented_heads) > 0:
                        num_to_sample = min(args.augment_batch_size, len(unrepresented_heads))
                        indices = torch.randperm(len(unrepresented_heads), device=args.gpu)[:num_to_sample]
                        batch_unrep = unrepresented_heads[indices]
                        
                        padding_size = args.augment_batch_size - num_to_sample
                        if padding_size > 0:
                            # Sample the padding strictly from the current snapshot's pool
                            heads = torch.cat([batch_unrep, torch.randint(start_ent, end_ent, (padding_size,), device=args.gpu)])
                        else:
                            heads = batch_unrep
                    else:
                        # Sample totally randomly but strictly from the current snapshot's pool
                        heads = torch.randint(start_ent, end_ent, (args.augment_batch_size,)).to(args.gpu)
                        
                    rels = torch.randint(0, (num_old_rel + 1) // 2, (args.augment_batch_size,)).to(args.gpu) * 2

                    with torch.no_grad():
                        scores = teacher.decoder.predict(x_old, rel_emb_old, heads, rels, kg)
                        max_score = scores.max(dim=1).values
                        probs = torch.softmax(scores, dim=1)
                        entropy = -torch.sum(probs * torch.log(probs + 1e-9), dim=1) / math.log(num_old_ent)
                        mask = (max_score > args.augment_threshold_logit) & (entropy < args.augment_threshold_conf)

                        valid_h = heads[mask]
                        valid_r = rels[mask]
                        
                        if valid_h.numel() > 0:
                            valid_pairs = torch.stack([valid_h, valid_r], dim=1)
                            augmented_facts.append(valid_pairs)
                    
                    if len(augmented_facts) > 0:
                        current_facts = torch.cat(augmented_facts, dim=0)
                        unique_facts = torch.unique(current_facts, dim=0)
                        augmented_facts = [unique_facts]
                        sample_num = unique_facts.size(0)

                        if args.force_coverage:
                            covered_heads, counts = torch.unique(unique_facts[:, 0], return_counts=True)
                            all_counts = torch.zeros(num_old_ent, dtype=torch.long, device=args.gpu)
                            all_counts[covered_heads] = counts
                            
                            unrep_mask = all_counts[start_ent:end_ent] < args.target_coverage_ent
                            unrepresented_heads = torch.arange(start_ent, end_ent, device=args.gpu)[unrep_mask]

                facts = augmented_facts[0].to(args.gpu) if len(augmented_facts) > 0 else torch.empty((0, 2), dtype=torch.long, device=args.gpu)
                if not args.force_coverage and facts.size(0) > target_size:
                    indices = torch.randperm(facts.size(0), device=facts.device)[:target_size]
                    facts = facts[indices]

                print(f'iterated {cnt} rounds to create {facts.size(0)} augmented facts for pool {i}')
                all_facts.append(facts)

            final_facts = torch.cat(all_facts, dim=0)
            print(f'generated {len(final_facts)} augmented facts from conf_logit_per_snapshot')
            return final_facts


        cnt = 0
        unrepresented_heads = torch.arange(num_old_ent, device=args.gpu)
        # valid_rel_indices = torch.arange(0, (num_old_rel + 1) // 2, device=args.gpu) * 2
        # unrepresented_rels = valid_rel_indices.clone()

        while True:
            if args.force_coverage:
                # if len(unrepresented_heads) == 0 and len(unrepresented_rels) == 0:
                if len(unrepresented_heads) == 0 or sample_num >= size:
                    break
            else:
                if sample_num >= size:
                    break
                    
            if cnt >= args.max_iter:
                print(f"Warning: Reached maximum iterations ({args.max_iter}) during augment sampling.")
                break
                
            cnt += 1
            if args.force_coverage and len(unrepresented_heads) > 0:
                num_to_sample = min(args.augment_batch_size, len(unrepresented_heads))
                indices = torch.randperm(len(unrepresented_heads), device=args.gpu)[:num_to_sample]
                batch_unrep = unrepresented_heads[indices]
                
                padding_size = args.augment_batch_size - num_to_sample
                if padding_size > 0:
                    heads = torch.cat([batch_unrep, torch.randint(0, num_old_ent, (padding_size,), device=args.gpu)])
                else:
                    heads = batch_unrep
            else:
                heads = torch.randint(0, num_old_ent, (args.augment_batch_size,)).to(args.gpu)

            # if args.force_coverage and len(unrepresented_rels) > 0:
            #     num_r_to_sample = min(args.augment_batch_size, len(unrepresented_rels))
            #     r_indices = torch.randperm(len(unrepresented_rels), device=args.gpu)[:num_r_to_sample]
            #     batch_unrep_r = unrepresented_rels[r_indices]
                
            #     r_padding_size = args.augment_batch_size - num_r_to_sample
            #     if r_padding_size > 0:
            #         pad_rels = torch.randint(0, (num_old_rel + 1) // 2, (r_padding_size,), device=args.gpu) * 2
            #         rels = torch.cat([batch_unrep_r, pad_rels])
            #     else:
            #         rels = batch_unrep_r
                    
            #     rels = rels[torch.randperm(args.augment_batch_size, device=args.gpu)]
            # else:
            #     rels = torch.randint(0, (num_old_rel + 1) // 2, (args.augment_batch_size,)).to(args.gpu) * 2
            rels = torch.randint(0, (num_old_rel + 1) // 2, (args.augment_batch_size,)).to(args.gpu) * 2
            
            if args.augment_train_logit == 'confidence':
                with torch.no_grad():
                    scores = teacher.decoder.predict(x_old, rel_emb_old, heads, rels, kg)
                    
                    # Evaluate candidate entities up to num_old_ent
                    candidate_scores = scores[:, :num_old_ent]
                
                    # Convert to probability distribution
                    probs = torch.softmax(candidate_scores, dim=1)
                    
                    # Calculate Shannon entropy
                    log_probs = torch.log(probs + 1e-10)
                    entropy = -torch.sum(probs * log_probs, dim=1) / math.log(num_old_ent)
                    
                    # Filter based on threshold
                    # Note: Lower entropy implies higher confidence. If you meant the entropy should literally be "over" the threshold, change to `>` instead.
                    if args.augment_threshold_conf is not None:
                        mask = entropy < args.augment_threshold_conf
                    else:
                        mask = torch.ones_like(entropy, dtype=torch.bool)
                    
                    valid_heads = heads[mask]
                    valid_rels = rels[mask]
                    
                    if valid_heads.numel() > 0:
                        valid_pairs = torch.stack([valid_heads, valid_rels], dim=1)
                        augmented_facts.append(valid_pairs)
            elif args.augment_train_logit == 'logit':
                with torch.no_grad():
                    scores = teacher.decoder.predict(x_old, rel_emb_old, heads, rels, kg)

                    max_score = scores.max(dim=1).values
                    
                    mask = max_score > args.augment_threshold_logit

                    valid_h = heads[mask]
                    valid_r = rels[mask]
                    
                    if valid_h.numel() > 0:
                        valid_pairs = torch.stack([valid_h, valid_r], dim=1)
                        augmented_facts.append(valid_pairs)
            elif args.augment_train_logit == 'query_energy':
                with torch.no_grad():
                    energy = torch.norm(x_old[heads] * rel_emb_old[rels], p=2, dim=1)
                    
                    _, top_indices = torch.topk(energy, k=min(100, energy.size(0)))
                    
                    mask = torch.zeros(args.augment_batch_size, dtype=torch.bool, device=args.gpu)
                    mask[top_indices] = True
                    
                    valid_heads = heads[mask]
                    valid_rels = rels[top_indices]

                    if valid_heads.numel() > 0:
                        valid_pairs = torch.stack([valid_heads, valid_rels], dim=1)
                        augmented_facts.append(valid_pairs)
                        
            elif args.augment_train_logit == 'conf_logit':
                with torch.no_grad():
                    scores = teacher.decoder.predict(x_old, rel_emb_old, heads, rels, kg)

                    # print(f'scores shape: {scores.shape}')

                    max_score = scores.max(dim=1).values
                    
                    # 1. Convert logits to probabilities
                    probs = torch.softmax(scores, dim=1)
                    
                    # 2. Calculate the entropy: -sum(p * log(p))
                    # Note: adding a small epsilon (1e-9) to avoid log(0)
                    # entropy = -torch.sum(probs * torch.log(probs + 1e-9), dim=1) 
                    entropy = -torch.sum(probs * torch.log(probs + 1e-9), dim=1) / math.log(num_old_ent)
                    
                    # 3. Filter out those that exceed the threshold_entropy, while maintaining the max_score condition
                    # Using `<` because we filter out the ones that exceed it (`>`)
                    mask = (max_score > args.augment_threshold_logit) & (entropy < args.augment_threshold_conf)
                    
                    # if args.force_coverage:
                    #     force_mask = head_retries[heads] > 1000
                    #     mask = mask | force_mask

                    valid_h = heads[mask]
                    valid_r = rels[mask]
                    
                    if valid_h.numel() > 0:
                        valid_pairs = torch.stack([valid_h, valid_r], dim=1)
                        augmented_facts.append(valid_pairs)

            # Force add is now handled dynamically inside the batch mask assignment

            if len(augmented_facts) > 0:
                current_facts = torch.cat(augmented_facts, dim=0)
                unique_facts = torch.unique(current_facts, dim=0)
                augmented_facts = [unique_facts]
                sample_num = unique_facts.size(0)

                if args.force_coverage:
                    covered_heads, counts = torch.unique(unique_facts[:, 0], return_counts=True)
                    all_counts = torch.zeros(num_old_ent, dtype=torch.long, device=args.gpu)
                    all_counts[covered_heads] = counts
                    
                    unrep_mask = all_counts < args.target_coverage_ent
                    unrepresented_heads = torch.arange(num_old_ent, device=args.gpu)[unrep_mask]
                    
                    # covered_rels, r_counts = torch.unique(unique_facts[:, 1], return_counts=True)
                    # all_r_counts = torch.zeros(num_old_rel, dtype=torch.long, device=args.gpu)
                    # all_r_counts[covered_rels] = r_counts
                    
                    # unrep_r_mask = all_r_counts[valid_rel_indices] < args.target_coverage_rel
                    # unrepresented_rels = valid_rel_indices[unrep_r_mask]

        facts = augmented_facts[0].to(args.gpu)
        if not args.force_coverage and sample_num > size:
            indices = torch.randperm(sample_num, device=facts.device)[:size]
            facts = facts[indices]

        print(f'iterated {cnt} rounds to create {facts.size(0)} augmented facts')

        return facts

def build_augmented_facts2(kg, size, teacher):
    """
    Build augmented facts using force_coverage and conf_logit method.
    Different from build_augmented_facts: 
    1. Pre-compute softmax distribution over relations for all heads based on dot product
    2. Sample heads as usual
    3. For each sampled head, sample a relation based on the softmax distribution
    """
    print(f'Building augmented facts with method2: force_coverage={args.force_coverage}, augment_train_logit={args.augment_train_logit}')

    num_old_ent = kg.snapshots[args.snapshot - 1].num_entities
    num_old_rel = kg.snapshots[args.snapshot - 1].num_relations
    
    x_old = teacher.get_buffer(f'old_data_{args.snapshot - 1}_x').to(args.gpu)
    rel_emb_old = teacher.get_buffer(f'old_data_{args.snapshot - 1}_rel_emb').to(args.gpu)
    
    cnt = 0
    sample_num = 0
    augmented_facts = []
    unrepresented_heads = torch.arange(num_old_ent, device=args.gpu)
    
    # Pre-compute valid relation indices and their embeddings (only even indices)
    valid_rel_indices = torch.arange(0, (num_old_rel + 1) // 2, device=args.gpu) * 2
    valid_rel_embeddings = rel_emb_old[valid_rel_indices]  # (num_valid_rels, emb_dim)
    
    # Pre-compute softmax distribution over relations for all heads
    with torch.no_grad():
        relation_scores = torch.mm(x_old, valid_rel_embeddings.t())  # (num_old_ent, num_valid_rels)
        relation_probs = F.softmax(relation_scores, dim=1)  # (num_old_ent, num_valid_rels)
    
    while True:
        if args.force_coverage:
            if len(unrepresented_heads) == 0:
                break
        else:
            if sample_num >= size:
                break
                
        if cnt >= args.max_iter:
            print(f"Warning: Reached maximum iterations ({args.max_iter}) during augment sampling.")
            break
            
        cnt += 1
        
        # Sample heads (same as in build_augmented_facts)
        if args.force_coverage and len(unrepresented_heads) > 0:
            num_to_sample = min(args.augment_batch_size, len(unrepresented_heads))
            indices = torch.randperm(len(unrepresented_heads), device=args.gpu)[:num_to_sample]
            batch_unrep = unrepresented_heads[indices]
            
            padding_size = args.augment_batch_size - num_to_sample
            if padding_size > 0:
                heads = torch.cat([batch_unrep, torch.randint(0, num_old_ent, (padding_size,), device=args.gpu)])
            else:
                heads = batch_unrep
        else:
            heads = torch.randint(0, num_old_ent, (args.augment_batch_size,)).to(args.gpu)
        
        # NEW: Sample relations for each head based on pre-computed softmax distribution
        with torch.no_grad():
            head_rel_probs = relation_probs[heads]  # (B, num_valid_rels)
            # Sample one relation per head based on the softmax distribution
            rel_local_indices = torch.multinomial(head_rel_probs, num_samples=1).squeeze(1)  # (B,)
            rels = valid_rel_indices[rel_local_indices]  # (B,)
        
        # Filter based on confidence threshold (same as build_augmented_facts)
        if args.augment_train_logit == 'conf_logit':
            with torch.no_grad():
                scores = teacher.decoder.predict(x_old, rel_emb_old, heads, rels, kg)
                
                max_score = scores.max(dim=1).values
                probs = torch.softmax(scores, dim=1)
                entropy = -torch.sum(probs * torch.log(probs + 1e-9), dim=1) / math.log(num_old_ent)
                
                mask = (max_score > args.augment_threshold_logit) & (entropy < args.augment_threshold_conf)
                
                valid_h = heads[mask]
                valid_r = rels[mask]
                
                if valid_h.numel() > 0:
                    valid_pairs = torch.stack([valid_h, valid_r], dim=1)
                    augmented_facts.append(valid_pairs)
        
        if len(augmented_facts) > 0:
            current_facts = torch.cat(augmented_facts, dim=0)
            unique_facts = torch.unique(current_facts, dim=0)
            augmented_facts = [unique_facts]
            sample_num = unique_facts.size(0)
            
            if args.force_coverage:
                covered_heads, counts = torch.unique(unique_facts[:, 0], return_counts=True)
                all_counts = torch.zeros(num_old_ent, dtype=torch.long, device=args.gpu)
                all_counts[covered_heads] = counts
                
                unrep_mask = all_counts < args.target_coverage_ent
                unrepresented_heads = torch.arange(num_old_ent, device=args.gpu)[unrep_mask]
    
    facts = augmented_facts[0].to(args.gpu) if len(augmented_facts) > 0 else torch.empty((0, 2), dtype=torch.long, device=args.gpu)
    
    if not args.force_coverage and sample_num > size:
        indices = torch.randperm(sample_num, device=facts.device)[:size]
        facts = facts[indices]
    
    print(f'iterated {cnt} rounds to create {facts.size(0)} augmented facts using method2')
    
    return facts

def build_pseudo_triples(aug_pairs, kg, size, teacher):
    heads, rels = aug_pairs[:, 0], aug_pairs[:, 1]
    x_old = teacher.get_buffer(f'old_data_{args.snapshot - 1}_x').to(args.gpu)
    rel_emb_old = teacher.get_buffer(f'old_data_{args.snapshot - 1}_rel_emb').to(args.gpu)
    num_old_entities = kg.snapshots[args.snapshot - 1].num_entities
    
    pseudo_triples = []
    
    with torch.no_grad():
        for i in range(0, len(heads), args.augment_batch_size):
            batch_heads = heads[i:i+args.augment_batch_size]
            batch_rels = rels[i:i+args.augment_batch_size]
            scores = teacher.decoder.predict(x_old, rel_emb_old, batch_heads, batch_rels, kg)[:, :num_old_entities]

            topk_val, topk_idx = torch.topk(scores, k=args.pseudo_top_k)
            
            # Expand heads and rels to match the shape of topk_idx
            B = batch_heads.size(0)
            h_expanded = batch_heads.unsqueeze(1).expand(B, args.pseudo_top_k).reshape(-1)
            r_expanded = batch_rels.unsqueeze(1).expand(B, args.pseudo_top_k).reshape(-1)
            t_expanded = topk_idx.reshape(-1)
            
            # Stack to create (B*k, 3) triples
            batch_triples = torch.stack([h_expanded, r_expanded, t_expanded], dim=1)
            pseudo_triples.append(batch_triples)
            
    if len(pseudo_triples) > 0:
        # Accumulate the triples
        pseudo_triples = torch.cat(pseudo_triples, dim=0)
        
        # Randomly sample 'size' triples
        num_triples = pseudo_triples.size(0)
        indices = torch.randperm(num_triples, device=pseudo_triples.device)[:size]
        sampled_triples = pseudo_triples[indices]
        
        return sampled_triples
    else:
        return torch.empty((0, 3), dtype=torch.long, device=args.gpu)


import torch

def local_sampling(edge_index, edge_type, max_neighbors=25, keep_prob=0.8):
    """
    Samples edges locally up to `max_neighbors`, while ensuring stochasticity
    so that even sparse nodes have a chance of losing neighbors.
    
    Args:
        edge_index (Tensor): Shape (2, E) where col 0 is source, col 1 is target.
        max_neighbors (int): Maximum number of neighbors to keep per node.
        keep_prob (float): Probability of an edge surviving the initial stochastic drop.
        edge_type (Tensor, optional): Shape (E,) containing relation types.
        
    Returns:
        sampled_edge_index (Tensor): Shape (E_sampled, 2)
        sampled_edge_type (Tensor, optional): Shape (E_sampled,) if provided.
    """
    # ==========================================
    # STAGE 1: Stochastic Edge Dropout
    # ==========================================
    # This guarantees that ALL nodes (dense or sparse) experience variance.
    # A node with 1 neighbor has a (1 - keep_prob) chance of losing it entirely.
    if keep_prob < 1.0:
        surviving_mask = torch.rand(edge_index.size(1), device=edge_index.device) < keep_prob
        edge_index = edge_index[:, surviving_mask]
        edge_type = edge_type[surviving_mask]
            
        # Early exit if all edges were dropped
        if edge_index.size(0) == 0 or max_neighbors == 0:
            return edge_index, edge_type

    # ==========================================
    # STAGE 2: Local Maximum Capping
    # ==========================================
    # We now apply the ranking trick ONLY to the surviving edges.
    targets = edge_index[1, :]

    # Generate random weights for uniform sampling within the remaining neighborhood
    rand_weights = torch.rand(edge_index.size(1), dtype=torch.float64, device=edge_index.device)
    scores = targets.double() + rand_weights

    # Sort edges by target ID, randomized within groups
    sorted_indices = torch.argsort(scores)
    sorted_targets = targets[sorted_indices]

    # Find boundaries where the target node ID changes
    change_mask = torch.cat([
        torch.tensor([True], device=edge_index.device),
        sorted_targets[1:] != sorted_targets[:-1]
    ])

    group_starts = torch.nonzero(change_mask, as_tuple=False).squeeze(1)
    group_ids = torch.cumsum(change_mask, dim=0) - 1
    element_group_starts = group_starts[group_ids]

    # Calculate local rank for each edge
    ranks = torch.arange(edge_index.size(1), device=edge_index.device) - element_group_starts

    # Mask out edges that exceed max_neighbors
    keep_mask = ranks < max_neighbors

    final_indices = sorted_indices[keep_mask]
    sampled_edge_index = edge_index[:, final_indices]
    sampled_edge_type = edge_type[final_indices]
    return sampled_edge_index, sampled_edge_type

def build_virtual_edges(similar_entities_map, edge_index, edge_type, sample_size=None):
    # Only use forward (non-inverse) relation edges.
    # Inverse relation IDs are odd; if added to train_with_pseudo_triple and then
    # the dataset adds r+1 for the inverse, the ID would go out of range.
    if args.inverse:
        forward_mask = (edge_type % 2 == 0)
        edge_index = edge_index[:, forward_mask]
        edge_type = edge_type[forward_mask]

    num_sampled = edge_index.shape[1]
    if sample_size is None:
        sample_size = num_sampled

    if sample_size <= num_sampled:
        sample_idx = torch.randperm(num_sampled)[:sample_size]
    else:
        sample_idx = torch.randint(0, num_sampled, (sample_size,))

    v_edges = edge_index[:, sample_idx].clone()
    v_types = edge_type[sample_idx].clone()

    for i in range(sample_size):
        u = v_edges[0, i].item()
        v = v_edges[1, i].item()

        u_sims = similar_entities_map.get(u, [])
        v_sims = similar_entities_map.get(v, [])

        u_has_sims = len(u_sims) > 0
        v_has_sims = len(v_sims) > 0

        if u_has_sims and v_has_sims:
            # Both have similar entities — randomly choose which to corrupt
            if torch.rand(1).item() < 0.5:
                v_edges[0, i] = u_sims[torch.randint(0, len(u_sims), (1,)).item()]
            else:
                v_edges[1, i] = v_sims[torch.randint(0, len(v_sims), (1,)).item()]
        elif u_has_sims:
            v_edges[0, i] = u_sims[torch.randint(0, len(u_sims), (1,)).item()]
        elif v_has_sims:
            v_edges[1, i] = v_sims[torch.randint(0, len(v_sims), (1,)).item()]
        # else: neither has similar entities — leave the edge unchanged

    return v_edges, v_types