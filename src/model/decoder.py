import torch
import torch.nn as nn
import torch.nn.functional as F

from src.parse_args import args

def apply_ortho_grad_hook(args, h_emb, r_emb, t_emb, head, rel, tail, label):
    if not getattr(args, 'ortho_grad', False):
        return

    # chunk_indices indicates which "block" a negative sample belongs to.
    chunk_indices = torch.cumsum(label == 1, dim=0) - 1
    pos_indices = torch.nonzero(label == 1).squeeze(1)
    
    if len(pos_indices) == 0:
        return
        
    pos_heads = head[pos_indices[chunk_indices]]
    # pos_rels = rel[pos_indices[chunk_indices]]
    pos_tails = tail[pos_indices[chunk_indices]]
    
    is_neg = (label == 0)
    # A corrupted entity in a negative sample differs from the chunk's positive sample
    corrupt_head = is_neg & (head != pos_heads)
    # corrupt_rel = is_neg & (rel != pos_rels)
    corrupt_tail = is_neg & (tail != pos_tails)
    
    def get_ortho_hook(corrupt_mask, v_detached):
        def hook(grad):
            v_norm_sq = v_detached.norm(dim=1, keepdim=True)**2 + 1e-9
            proj = (grad * v_detached).sum(dim=1, keepdim=True) / v_norm_sq * v_detached
            mask = corrupt_mask.unsqueeze(1).type_as(grad)
            return grad - mask * proj
        return hook

    if h_emb.requires_grad:
        h_emb.register_hook(get_ortho_hook(corrupt_head, h_emb.detach()))
    # if r_emb.requires_grad:
        # r_emb.register_hook(get_ortho_hook(corrupt_rel, r_emb.detach()))
    if t_emb.requires_grad:
        t_emb.register_hook(get_ortho_hook(corrupt_tail, t_emb.detach()))

def apply_triple_weight_hook(args, h_emb, r_emb, t_emb):
    if not getattr(args, 'triple_weight', False):
        return

    h_detached = h_emb.detach()
    r_detached = r_emb.detach()
    t_detached = t_emb.detach()

    def get_weight_hook(other1, other2):
        def hook(grad):
            norm = (other1 * other2).norm(p=2, dim=1, keepdim=True) + 1e-9
            return (grad / norm) * args.grad_weight
        return hook

    if h_emb.requires_grad:
        h_emb.register_hook(get_weight_hook(r_detached, t_detached))
    if r_emb.requires_grad:
        r_emb.register_hook(get_weight_hook(h_detached, t_detached))
    if t_emb.requires_grad:
        t_emb.register_hook(get_weight_hook(h_detached, r_detached))

class Decoder:
    def __init__(self):
        pass

    def __call__(self, entity_embedding, relation_embedding, triplets):
        '''
        given the entity embeddings, relation embeddings and triplets, calculate the score of each triplet \\
        used during training to calculate loss 
        
        :param entity_embedding: the embeddings of entities 
        :param relation_embedding: the embeddings of relations 
        :param triplets: the triplets to calculate the scores of

        :returns score:
        '''
        pass

    def loss(self, ent_emb, rel_emb, head, rel, tail, label):
        pass

    def predict(self, ent_emb, rel_emb, head, rel, kg):
        pass

    def split_pn_score(self, score, label):
        """
        split postive triples and negtive triples
        :param score: scores of all facts
        :param label: postive facts: 1, negtive facts: -1
        """
        p_score = score[torch.where(label > 0)]
        n_score = (score[torch.where(label <= 0)]).reshape(-1, args.neg_ratio).mean(dim=1)
        return p_score, n_score
    
    def freeze(self):
        pass


class DistMult(Decoder):
    def __init__(self, use_cos=False):
        super(DistMult, self).__init__()
        self.use_cos = use_cos

    def loss(self, ent_emb, rel_emb, head, rel, tail, label):
        h_emb = ent_emb[head] # (num_triples, emb_dim)
        r_emb = rel_emb[rel]
        if args.concat_rel_emb:
            r_emb = torch.concat([r_emb, r_emb], dim=1)
        t_emb = ent_emb[tail]

        apply_ortho_grad_hook(args, h_emb, r_emb, t_emb, head, rel, tail, label)
        apply_triple_weight_hook(args, h_emb, r_emb, t_emb)

        if self.use_cos:
            score = F.cosine_similarity(h_emb * r_emb, t_emb, dim=1) # (num_triples)
        else:
            score = torch.sum(h_emb * r_emb * t_emb, dim=1) # (num_triples)

        if args.loss_func == 'margin':
            p_score, n_score = self.split_pn_score(score, label)
            y = torch.Tensor([-1]).to(args.gpu)
            return F.margin_ranking_loss(p_score, n_score, y, margin=args.margin) / len(label)
        elif args.loss_func == 'bce':
            return F.binary_cross_entropy_with_logits(score, label)
        elif args.loss_func == 'masked_bce':
            raw_loss = F.binary_cross_entropy_with_logits(score, label, reduction='none')
            keep_mask = (label == 1.0) | ((label == 0.0) & (score > args.threshold_score))
            masked_loss = raw_loss * keep_mask.float()
            return masked_loss.mean()
        elif args.loss_func == 'infonce':
            score = score / args.info_nce_temperature
            try:
                score = score.view(-1, args.neg_ratio + 1)
            except RuntimeError:
                raise RuntimeError(f"Cannot reshape score with shape {score.shape} and neg_ratio {args.neg_ratio}")

            # Target is always 0 (the first element is the positive sample)
            target = torch.zeros(score.size(0), dtype=torch.long, device=score.device)

            return F.cross_entropy(score, target)
        elif args.loss_func == 'adversarial_bce':
            raw_loss = F.binary_cross_entropy_with_logits(score, label, reduction='none')

            # --- Self-adversarial negative sampling (RotatE) ---
            # Batch layout: for each positive, neg_ratio negatives follow it.
            pos_mask = label > 0
            neg_mask = label <= 0

            pos_loss = raw_loss[pos_mask]                              # (num_pos,)
            neg_scores = score[neg_mask].view(-1, args.neg_ratio)      # (num_pos, neg_ratio)
            neg_loss   = raw_loss[neg_mask].view(-1, args.neg_ratio)   # (num_pos, neg_ratio)

            # Softmax weights from negative scores (detached so no gradient flows through weights)
            adv_temp = getattr(args, 'adversarial_temperature', 1.0)
            neg_weights = F.softmax(neg_scores.detach() * adv_temp, dim=1)  # (num_pos, neg_ratio)

            # Weighted negative loss per positive, then average across all positives
            weighted_neg_loss = (neg_weights * neg_loss).sum(dim=1)    # (num_pos,)

            return pos_loss.mean() + weighted_neg_loss.mean()
        elif args.loss_func == 'focal':
            raw_loss = F.binary_cross_entropy_with_logits(score, label, reduction='none')
            pt = torch.exp(-raw_loss)
            gamma = getattr(args, 'focal_gamma', 2.0)
            focal_loss = ((1 - pt) ** gamma) * raw_loss
            return focal_loss.mean()
        # (Optional) One-Sided Focal Loss:
        # elif args.loss_func == 'focal':
        #     p = torch.sigmoid(score)
        #     bce = F.binary_cross_entropy_with_logits(score, label, reduction='none')
            
        #     # Apply (p^gamma) only to negatives, use weight=1.0 for positives
        #     gamma = getattr(args, 'focal_gamma', 2.0)
        #     modulating_factor = torch.where(label == 1.0, 1.0, p ** gamma)
            
        #     focal_loss = modulating_factor * bce
        #     return focal_loss.mean()

        return None

    def predict(self, ent_emb, rel_emb, head, rel, kg):
        if args.valid:
            num_entities = kg.snapshots[args.snapshot].num_entities
            # print(f'num_entities from predict(): {num_entities}')
        else:
            num_entities = kg.snapshots[args.snapshot_test].num_entities

        h_emb = ent_emb[head] # (num_queries, emb_dim) 
        r_emb = rel_emb[rel] # (num_queries, emb_dim) 
        if args.concat_rel_emb:
            r_emb = torch.concat([r_emb, r_emb], dim=1)
        cand_emb = ent_emb[:num_entities] # (num_entities, emb_dim) 

        query_emb = h_emb * r_emb # (num_queries, emb_dim) 
        query_emb = query_emb.unsqueeze(1) # (num_queries, 1, emb_dim)

        if self.use_cos:
            cand_emb = cand_emb.unsqueeze(0) # (1, num_entities, emb_dim)
            res = F.cosine_similarity(query_emb, cand_emb, dim=2) # (num_queries, num_entities)
        else:
            res = query_emb * cand_emb # (num_queries, num_entities, emb_dim)
            res = torch.sum(res, dim=-1).to(args.gpu) # (num_queries, num_entities)
        # print(f'shape of res: {res.shape}')

        return res
  
    
class TransE(Decoder):
    def __init__(self):
        self.margin_loss_func = nn.MarginRankingLoss(margin=float(args.margin), reduction="sum")

    # def __call__(self, entity_embedding, relation_embedding, triplets):
    #     h,r,t = triplets.transpose()

    #     # device = entity_embedding.device
    #     # h_idx = torch.as_tensor(h, dtype=torch.long, device=device)
    #     # r_idx = torch.as_tensor(r, dtype=torch.long, device=device)
    #     # t_idx = torch.as_tensor(t, dtype=torch.long, device=device)
    #     h_idx = torch.as_tensor(h, dtype=torch.long).to(args.gpu)
    #     r_idx = torch.as_tensor(r, dtype=torch.long).to(args.gpu)
    #     t_idx = torch.as_tensor(t, dtype=torch.long).to(args.gpu)

    #     h_emb = entity_embedding[h_idx]  # (num_triplets, emb_dim)
    #     r_emb = relation_embedding[r_idx]  # (num_triplets, emb_dim)
    #     t_emb = entity_embedding[t_idx]  # (num_triplets, emb_dim)

    #     h_emb = self.norm_ent(h_emb)
    #     r_emb = self.norm_rel(r_emb)
    #     t_emb = self.norm_ent(t_emb)

    #     score = args.margin - torch.norm(h_emb + r_emb - t_emb, 1, -1)

    #     return score

    def loss(self, ent_emb, rel_emb, head, rel, tail, label):
        h_emb = ent_emb[head] # (num_triples, emb_dim)
        r_emb = rel_emb[rel]
        t_emb = ent_emb[tail]

        apply_ortho_grad_hook(args, h_emb, r_emb, t_emb, head, rel, tail, label)
        apply_triple_weight_hook(args, h_emb, r_emb, t_emb)

        h_emb = self.norm_ent(h_emb)
        r_emb = self.norm_rel(r_emb)
        t_emb = self.norm_ent(t_emb)

        l = h_emb.shape[0]

        score = torch.norm(h_emb + r_emb - t_emb, 1, -1)
        p_score, n_score = self.split_pn_score(score, label)
        y = torch.Tensor([-1]).to(args.gpu)

        return self.margin_loss_func(p_score, n_score, y) / l

    def predict(self, ent_emb, rel_emb, head, rel, kg):
        if args.valid:
            num_entities = kg.snapshots[args.snapshot].num_entities
            # print(f'num_entities from predict(): {num_entities}')
        else:
            num_entities = kg.snapshots[args.snapshot_test].num_entities

        h_emb = ent_emb[head] # (num_queries, emb_dim) 
        r_emb = rel_emb[rel] # (num_queries, emb_dim) 
        cand_emb = ent_emb[:num_entities] # (num_entities, emb_dim) 

        h_emb = self.norm_ent(h_emb)
        r_emb = self.norm_rel(r_emb)
        cand_emb = self.norm_ent(cand_emb)

        query_emb = h_emb + r_emb # (num_queries, emb_dim)
        # query_emb = query_emb.unsqueeze(1) # (num_queries, 1, emb_dim) 

        # res = query_emb - cand_emb # (num_queries, num_entities, emb_dim)
        # res = args.margin - torch.norm(res, 1, -1) # (num_queries, num_entities) 

        res = args.margin - torch.cdist(query_emb, cand_emb, p=1.0)
        # res = torch.sigmoid(res)

        return res


    def norm_rel(self, r):
        return nn.functional.normalize(r, 2, -1)

    def norm_ent(self, e):
        return nn.functional.normalize(e, 2, -1)

class RotatE(Decoder):
    def __init__(self):
        super().__init__()
        self.margin_loss_func = nn.MarginRankingLoss(margin=float(args.margin), reduction="sum")
        self.pi = 3.14159265358979323846
        self.embedding_range = (float(args.margin) + 2.0) / float(args.emb_dim // 2)

    def __call__(self, entity_embedding, relation_embedding, triplets):
        h,r,t = triplets.transpose()

        h_idx = torch.as_tensor(h, dtype=torch.long).to(args.gpu)
        r_idx = torch.as_tensor(r, dtype=torch.long).to(args.gpu)
        t_idx = torch.as_tensor(t, dtype=torch.long).to(args.gpu)

        h_emb = entity_embedding[h_idx]  # (num_triplets, emb_dim)
        r_emb = relation_embedding[r_idx]  # (num_triplets, emb_dim)
        t_emb = entity_embedding[t_idx]  # (num_triplets, emb_dim)

        score = args.margin - self.calc_distance(h_emb, r_emb, t_emb)

        return score

    def split_pn_score(self, score, label):
        p_score = score[torch.where(label > 0)]
        n_score = (score[torch.where(label <= 0)]).reshape(-1, args.neg_ratio).mean(dim=1)
        return p_score, n_score

    def calc_distance(self, h_emb, r_emb, t_emb):
        re_head, im_head = torch.chunk(h_emb, 2, dim=-1)
        re_tail, im_tail = torch.chunk(t_emb, 2, dim=-1)

        phase_rel = r_emb[..., :r_emb.shape[-1]//2] / (self.embedding_range / self.pi)
        
        re_rel = torch.cos(phase_rel)
        im_rel = torch.sin(phase_rel)
        
        re_score = re_head * re_rel - im_head * im_rel
        im_score = re_head * im_rel + im_head * re_rel
        
        re_score = re_score - re_tail
        im_score = im_score - im_tail
        
        score = torch.stack([re_score, im_score], dim=0)
        score = score.norm(dim=0).sum(dim=-1)
        return score

    def loss(self, ent_emb, rel_emb, head, rel, tail, label):
        h_emb = ent_emb[head]
        r_emb = rel_emb[rel]
        t_emb = ent_emb[tail]

        apply_ortho_grad_hook(args, h_emb, r_emb, t_emb, head, rel, tail, label)
        apply_triple_weight_hook(args, h_emb, r_emb, t_emb)

        l = h_emb.shape[0]

        distance = self.calc_distance(h_emb, r_emb, t_emb)
        p_score, n_score = self.split_pn_score(distance, label)
        y = torch.Tensor([-1]).to(args.gpu)

        return self.margin_loss_func(p_score, n_score, y) / l

    def predict(self, ent_emb, rel_emb, head, rel, kg):
        if args.valid:
            num_entities = kg.snapshots[args.snapshot].num_entities
        else:
            num_entities = kg.snapshots[args.snapshot_test].num_entities

        h_emb = ent_emb[head] # (num_queries, emb_dim) 
        r_emb = rel_emb[rel] # (num_queries, emb_dim) 
        cand_emb = ent_emb[:num_entities] # (num_entities, emb_dim) 

        re_head, im_head = torch.chunk(h_emb, 2, dim=-1)
        
        phase_rel = r_emb[..., :r_emb.shape[-1]//2] / (self.embedding_range / self.pi)
        re_rel = torch.cos(phase_rel)
        im_rel = torch.sin(phase_rel)

        re_query = re_head * re_rel - im_head * im_rel
        im_query = re_head * im_rel + im_head * re_rel
        
        re_query = re_query.unsqueeze(1) # (num_queries, 1, emb_dim//2)
        im_query = im_query.unsqueeze(1) # (num_queries, 1, emb_dim//2)

        re_cand, im_cand = torch.chunk(cand_emb, 2, dim=-1)
        re_cand = re_cand.unsqueeze(0) # (1, num_entities, emb_dim//2)
        im_cand = im_cand.unsqueeze(0) # (1, num_entities, emb_dim//2)

        re_score = re_query - re_cand
        im_score = im_query - im_cand

        score = torch.stack([re_score, im_score], dim=0)
        distance = score.norm(dim=0).sum(dim=-1) # (num_queries, num_entities)
        res = args.margin - distance

        return res