import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn.conv import MessagePassing, RGCNConv, FastRGCNConv, GCNConv
from src.model.GCN.MyRGCNConv import MyRGCNConv
from torch_geometric.utils import add_self_loops, degree
from torch_geometric.nn.inits import glorot, zeros

from src.parse_args import args
from src.model.decoder import DistMult, TransE, RotatE
from src.model.BaseModel import BaseModel

import math

torch.autograd.set_detect_anomaly(True)

class RGCN(BaseModel):
    def __init__(self, args, kg, ss_id=0):
        super(RGCN, self).__init__(args, kg)
        self.args = args
        self.kg = kg

        num_entities = self.kg.snapshots[ss_id].num_entities
        num_relations_conv = self.kg.snapshots[ss_id].num_relations
        num_relations_emb = self.kg.snapshots[ss_id].num_relations

        if not self.args.inverse:
            num_relations_conv *= 2
            

        self.entity_embedding = nn.Embedding(num_entities, args.emb_dim)
        if self.args.sep_rel_emb_dim:
            self.relation_embedding = nn.Parameter(torch.Tensor(num_relations_emb, args.emb_dim * 2))
        else:
            self.relation_embedding = nn.Parameter(torch.Tensor(num_relations_emb, args.emb_dim))
        
        # nn.init.xavier_uniform_(self.relation_embedding.weight)
        nn.init.xavier_uniform_(self.relation_embedding, gain=nn.init.calculate_gain('relu'))

        print(f'num_relations for RGCNConv: {num_relations_conv}')

        self.init_layers(args.emb_dim, args.hid_dim, num_relations_conv)

        self.init_decoder()

        self.p = 2
        self.q = args.alpha / 2

        if args.decoder == 'RotatE':
            self.parts = 2
            self.register_buffer('W', torch.Tensor([[[1, 0], [0, 1]], [[0, 1], [-1, 0]]]))
        elif args.decoder in ['DistMult', 'TransE']:
            self.parts = 1
            self.register_buffer('W', torch.Tensor([[[1]]]))
        else:
            self.parts = args.parts
            if self.parts == 1:
                self.register_buffer('W', torch.Tensor([[[1]]]))
            elif self.parts == 2:
                self.register_buffer('W', torch.Tensor([[[1, 0], [0, 1]], [[0, 1], [-1, 0]]]))
            elif self.parts == 4:
                self.register_buffer('W', torch.Tensor([[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                                                        [[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]],
                                                        [[0, 0, 1, 0], [0, 0, 0, -1], [-1, 0, 0, 0], [0, 1, 0, 0]],
                                                        [[0, 0, 0, 1], [0, 0, 1, 0], [0, -1, 0, 0], [-1, 0, 0, 0]]]))
            else:
                self.register_buffer('W', torch.Tensor([[[1]]]))

        self.raw_entities = torch.tensor([])
        if getattr(self.args, 'freeze_raw_entities', False):
            self.entity_embedding.weight.register_hook(self.freeze_raw_entities_hook)
        
        self.numrel = None
        self.degree_prev = None
        self.degree_curr = None

    def freeze_raw_entities_hook(self, grad):
        if len(self.raw_entities) > 0:
            grad_clone = grad.clone()
            raw_entities_device = self.raw_entities.to(grad.device)
            grad_clone[raw_entities_device] = 0
            return grad_clone
        return grad

    def pre_snapshot(self):
        edge_index = self.kg.snapshots[self.args.snapshot].edge_index
        edge_type = self.kg.snapshots[self.args.snapshot].edge_type

        if self.degree_curr is not None:
            self.degree_prev = self.degree_curr.clone()
        else:
            self.degree_prev = None

        self.degree_curr = torch.bincount(edge_index[1], minlength=self.kg.snapshots[self.args.snapshot].num_entities).to(self.args.gpu)

        numrel = torch.zeros(self.kg.snapshots[self.args.snapshot].num_entities, dtype=torch.float, device=self.args.gpu)
        for i in range(self.kg.snapshots[self.args.snapshot].num_entities):
            numrel[i] = torch.unique(edge_type[edge_index[1] == i]).size(0)
        self.numrel = numrel
        # if self.args.snapshot > 0 and self.args.use_selective_embeddings:
        if self.args.snapshot > 0:
            prev_ent_num = self.kg.snapshots[self.args.snapshot - 1].num_entities

            num_relation_types = torch.zeros(prev_ent_num)

            for i in range(prev_ent_num):
                num_relation_types[i] = torch.unique(edge_type[edge_index[1] == i]).size(0)

            self.raw_entities = torch.where(num_relation_types == 0)[0]
        if self.args.use_prototype:
            self.prototype_list_head = dict()
            self.prototype_list_tail = dict()
            for r in range(self.kg.snapshots[self.args.snapshot].num_relations):
                self.prototype_list_head[r] = torch.unique(edge_index[0][edge_type == r])
                self.prototype_list_tail[r] = torch.unique(edge_index[1][edge_type == r])

        if hasattr(self.args, 'virtual_edge') and self.args.virtual_edge:
            num_entities = self.kg.snapshots[self.args.snapshot].num_entities
            num_relations = self.kg.snapshots[self.args.snapshot].num_relations
            
            multi_hot = torch.zeros((num_entities, num_relations), device=self.args.gpu, dtype=torch.float32)
            heads = edge_index[0]
            tails = edge_index[1]
            multi_hot[heads, edge_type] = 1.0
            multi_hot[tails, edge_type] = 1.0
            
            similarity = torch.mm(multi_hot, multi_hot.t())
            similarity.fill_diagonal_(0)
            
            threshold = multi_hot.sum() / num_entities
            
            row_idx, col_idx = torch.where(similarity > threshold)
            
            self.similar_entities_map = {i: [] for i in range(num_entities)}
            
            r_np = row_idx.cpu().numpy()
            c_np = col_idx.cpu().numpy()
            for r, c in zip(r_np, c_np):
                self.similar_entities_map[r].append(c)

            # Build virtual edges and store on the snapshot for sharing with processor / distillRGCN
            from src.utils import build_virtual_edges
            v_edges, v_types = build_virtual_edges(self.similar_entities_map, edge_index, edge_type)
            self.kg.snapshots[self.args.snapshot].virtual_edge_index = v_edges
            self.kg.snapshots[self.args.snapshot].virtual_edge_type = v_types
        else:
            self.similar_entities_map = {}
            self.kg.snapshots[self.args.snapshot].virtual_edge_index = None
            self.kg.snapshots[self.args.snapshot].virtual_edge_type = None

        if self.args.gcn.lower() == 'myrgcn':
            num_entities = self.kg.snapshots[self.args.snapshot].num_entities
            num_relations = self.kg.snapshots[self.args.snapshot].num_relations
            if not self.args.inverse:
                num_relations *= 2
            
            # Send edge_index and edge_type to GPU for prepare_snapshot
            edge_index_gpu = edge_index.to(self.args.gpu)
            edge_type_gpu = edge_type.to(self.args.gpu)
            
            for conv in self.convs:
                conv.prepare_snapshot(edge_index_gpu, edge_type_gpu, num_entities, num_relations)
        
        if self.args.use_anchor_after0 and self.args.snapshot > 0:
            self.args.use_anchor = True


    def init_layers(self, emb_dim, hid_dim, num_relations_conv):
        self.convs = nn.ModuleList()
        for i in range(self.args.num_layers):
            in_dim = emb_dim if i == 0 else hid_dim
            out_dim = emb_dim if i == self.args.num_layers - 1 else hid_dim
            
            if args.gcn.lower() == 'fastrgcn':
                self.convs.append(FastRGCNConv(in_channels=in_dim, 
                                    out_channels=out_dim, 
                                    num_relations=num_relations_conv,
                                    num_blocks=args.block_dim,
                                    root_weight=self.args.self_loop,
                                    aggr=self.args.aggregation))
            elif args.gcn.lower() == 'rgcn':
                self.convs.append(RGCNConv(in_channels=in_dim, 
                                    out_channels=out_dim, 
                                    num_relations=num_relations_conv,
                                    num_blocks=args.block_dim,
                                    aggr=self.args.aggregation))
            elif args.gcn.lower() == 'myrgcn':
                self.convs.append(MyRGCNConv(in_channels=in_dim, 
                                    out_channels=out_dim, 
                                    num_relations=num_relations_conv,
                                    num_blocks=args.block_dim,
                                    root_weight=self.args.self_loop,
                                    aggr=self.args.aggregation))
            elif args.gcn.lower() == 'gcn':
                self.convs.append(GCNConv(in_channels=in_dim, 
                                    out_channels=out_dim, 
                                    add_self_loops=True,
                                    aggr=self.args.aggregation
                                    ))
        
        if args.activ_func == 'relu':
            self.activ_func = F.relu
        else:
            self.activ_func = F.relu

    def init_decoder(self):
        if args.decoder.lower() == 'distmult':
            self.args.logger.info(f'\tuse DistMult as decoder.')
            args.decoder = 'DistMult'
            self.decoder = DistMult(self.args.use_cos)
        elif args.decoder.lower() == 'transe':
            self.args.logger.info(f'\tuse TransE as decoder.')
            args.decoder = 'TransE'
            self.decoder = TransE()
        elif args.decoder.lower() == 'rotate':
            self.args.logger.info(f'\tuse RotatE as decoder.')
            args.decoder = 'RotatE'
            self.decoder = RotatE()
        else:
            self.args.logger.info(f'\tuse DistMult as decoder.')
            args.decoder = 'DistMult'
            self.decoder = DistMult(self.args.use_cos)

    def forward(self, edge_index, edge_type):
        '''
        :param entity: entity indices
        :param edge_index: information of edges, contains 2 lists with the index of the source node & destination node respectively, (2, num_edges) 
        :param edge_type: the type of relations each edges have, (num_edges)
        :param edge_norm: normalizing constants of each edges, (num_edges)

        :returns score:
        '''

        x = self.entity_embedding.weight
        
        if self.args.use_anchor:
            anchor = x
            if getattr(self.args, 'use_sep_anchor_weight', False) and self.args.snapshot > 0:
                if isinstance(self.args.anchor_weight_old, (list, tuple)):
                    if self.args.snapshot < len(self.args.anchor_weight_old):
                        w_old = self.args.anchor_weight_old[self.args.snapshot]
                    else:
                        w_old = self.args.anchor_weight_old[-1]
                else:
                    w_old = self.args.anchor_weight_old

                if isinstance(self.args.anchor_weight_new, (list, tuple)):
                    if self.args.snapshot < len(self.args.anchor_weight_new):
                        w_new = self.args.anchor_weight_new[self.args.snapshot]
                    else:
                        w_new = self.args.anchor_weight_new[-1]
                else:
                    w_new = self.args.anchor_weight_new

                old_ent_num = self.kg.snapshots[self.args.snapshot - 1].num_entities
                anchor_weight = torch.zeros((x.size(0), 1), device=x.device, dtype=torch.float)
                anchor_weight[:old_ent_num] = w_old
                anchor_weight[old_ent_num:] = w_new
            else:
                if isinstance(self.args.anchor_weight, (list, tuple)):
                    if self.args.snapshot < len(self.args.anchor_weight):
                        anchor_weight = self.args.anchor_weight[self.args.snapshot]
                    else:
                        anchor_weight = self.args.anchor_weight[-1]
                else:
                    anchor_weight = self.args.anchor_weight

            # Resolve base anchor weight for adaptive degree-based weight logic if enabled
            if isinstance(self.args.anchor_weight, (list, tuple)):
                if self.args.snapshot < len(self.args.anchor_weight):
                    base_anchor_weight = self.args.anchor_weight[self.args.snapshot]
                else:
                    base_anchor_weight = self.args.anchor_weight[-1]
            else:
                base_anchor_weight = self.args.anchor_weight

        for i, conv in enumerate(self.convs):
            if self.args.use_residual:
                res = x  # identity path
            if args.gcn != 'gcn':
                x = conv(edge_index=edge_index, edge_type=edge_type, x=x)
            else:
                x = conv(edge_index=edge_index, x=x)
            if self.args.use_residual:
                x = torch.mean(torch.stack([x, res], dim=0), dim=0)
            
            if i < self.args.num_layers - 1:
                # if self.args.normalize_by_numrel and self.args.test:
                #     x = x / (self.numrel + 1).unsqueeze(1)
                x = self.activ_func(x)
                x = F.dropout(x, p=args.dropout_general, training=self.training)

        if self.args.normalize_embeddings:
            x = F.normalize(x, p=2, dim=1)
        if self.args.normalize_by_numrel:
            x = x / (self.numrel + 1).unsqueeze(1)
        
        processed = x  # RGCN-processed embeddings before anchor mixing
        
        if self.args.use_anchor:
            if self.args.sensitivity > 0:
                # 260209 이전 sensitivity weight
                # weight = self.numrel / (self.numrel + self.args.sensitivity)
                # x = weight.unsqueeze(1) * x + (1 - weight).unsqueeze(1) * anchor
                
                # 260210 이전 sensitivity weight 
                # weight = 1 - torch.exp(-self.args.sensitivity * self.numrel.unsqueeze(1))
                # x = weight * anchor + (1 - weight) * x

                weight = 0.5 * (1 - torch.exp(-self.args.sensitivity * (self.numrel.unsqueeze(1) - 1))) # numrel = 0인 entity들은 어차피 x 0 돼서 selective embedding 받아야 됨 

                mask = self.numrel > 0
                if (weight[mask] < 0).any():
                    raise ValueError(f"Negative weight detected: {weight[mask].min()}")

                # x = weight * anchor + (1 - weight) * x
                x = torch.where(mask.unsqueeze(1), weight * anchor + (1 - weight) * x, x)
            elif self.args.anchor_weight_ada:
                weight = torch.full((x.size(0),), base_anchor_weight, device=x.device, dtype=torch.float)
                
                curr_degree = self.degree_curr
                prev_degree = self.degree_prev
                
                curr_high = curr_degree > self.args.degree_high_threshold
                curr_low = curr_degree < self.args.degree_low_threshold
                curr_mid = (curr_degree >= self.args.degree_low_threshold) & (curr_degree <= self.args.degree_high_threshold)
                
                if self.args.snapshot == 0 or prev_degree is None:
                    weight[curr_high] = 0.3
                    weight[curr_mid] = 0.5
                    weight[curr_low] = 0.7
                else:
                    if prev_degree.size(0) < x.size(0):
                        padded_prev_degree = torch.zeros(x.size(0), device=x.device, dtype=prev_degree.dtype)
                        padded_prev_degree[:prev_degree.size(0)] = prev_degree
                    else:
                        padded_prev_degree = prev_degree
                        
                    prev_high = padded_prev_degree > self.args.degree_high_threshold
                    prev_low = padded_prev_degree < self.args.degree_low_threshold
                    prev_mid = (padded_prev_degree >= self.args.degree_low_threshold) & (padded_prev_degree <= self.args.degree_high_threshold)
                    
                    # Current high
                    weight[curr_high & prev_high] = 0.5
                    weight[curr_high & prev_mid] = 0.3
                    weight[curr_high & prev_low] = 0.3
                    
                    # Current mid
                    weight[curr_mid & prev_high] = 0.7
                    weight[curr_mid & prev_mid] = 0.5
                    weight[curr_mid & prev_low] = 0.3
                    
                    # Current low
                    weight[curr_low & prev_high] = 0.7
                    weight[curr_low & prev_mid] = 0.7
                    weight[curr_low & prev_low] = 0.5

                x = weight.unsqueeze(1) * anchor + (1 - weight).unsqueeze(1) * x
            else:
                x = anchor_weight * anchor + (1 - anchor_weight) * x
                # x = anchor + (1 - anchor_weight) * x
                # x = (anchor + 0.5 * x) / (1 + 0.5)
        if self.args.use_selective_embeddings and len(self.raw_entities) > 0:
            mask = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
            mask[self.raw_entities] = True
            x = torch.where(mask.unsqueeze(1), self.entity_embedding.weight, x)

        if self.args.raw_x_sim:
            return x, processed
        else:
            return x

    def reg_loss(self, x):
        '''
        :param x: processed entity embeddings 
        '''
        loss = 0

        if self.args.no_reg_for_old_emb and self.args.snapshot > 0:
            old_ent_num = self.kg.snapshots[self.args.snapshot - 1].num_entities
            old_rel_num = self.kg.snapshots[self.args.snapshot - 1].num_relations
            
            if old_ent_num != self.kg.snapshots[self.args.snapshot].num_entities:
                loss += torch.mean(x[old_ent_num:].pow(2))
            if not self.args.no_reg_for_rel and old_rel_num != self.kg.snapshots[self.args.snapshot].num_relations:
                loss += torch.mean(self.relation_embedding[old_rel_num:].pow(2))
        else:
            loss = torch.mean(x.pow(2))
            if not self.args.no_reg_for_rel:
                 loss += torch.mean(self.relation_embedding.pow(2))
        
        if self.args.reg_rgcn_weight:
            for conv in self.convs:
                loss += torch.mean(conv.weight.pow(2)) * 0.1
        
        return loss
    
    def prototype_loss(self, x, head, rel, tail):
        # prototype_embedding_head = torch.zeros(self.kg.snapshots[self.args.snapshot].num_relations, self.args.emb_dim).to(self.args.gpu)
        prototype_embedding_tail = torch.zeros(self.kg.snapshots[self.args.snapshot].num_relations, self.args.emb_dim).to(self.args.gpu)
        for r in range(self.kg.snapshots[self.args.snapshot].num_relations):
            # prototype_embedding_head[r] = x[self.prototype_list_head[r]].mean(dim=0)
            prototype_embedding_tail[r] = x[self.prototype_list_tail[r]].mean(dim=0)
        
        # head_emb, tail_emb = x[head], x[tail]
        # rel_prototypes_head = prototype_embedding_head[rel]
        # rel_prototypes_tail = prototype_embedding_tail[rel]
        
        # target = torch.ones(head.size(0)).to(self.args.gpu)
        # # loss = F.cosine_embedding_loss(head_emb, rel_prototypes_head, target) + F.cosine_embedding_loss(tail_emb, rel_prototypes_tail, target)
        # loss = F.mse_loss(head_emb, rel_prototypes_head) + F.mse_loss(tail_emb, rel_prototypes_tail)
        # return loss

        head_emb = x[head]
        tail_proto_emb = prototype_embedding_tail[rel]
        rel_emb = self.relation_embedding[rel]

        head_rel = head_emb * rel_emb
        
        loss = F.mse_loss(head_rel, tail_proto_emb)
        return loss
            
    
    def loss(self, x, head, rel, tail, label, sample_edge_index, sample_edge_type):
        loss = self.decoder.loss(x, self.relation_embedding, head, rel, tail, label)
        if self.args.default_reg:
            loss += args.penalty * self.reg_loss(x)

        if getattr(self.args, 'regularization', 'w/o') != 'w/o':
            h_emb = x[head]
            r_emb = self.relation_embedding[rel]
            if getattr(self.args, 'concat_rel_emb', False):
                r_emb = torch.concat([r_emb, r_emb], dim=1)
            t_emb = x[tail]

            dim = h_emb.shape[1]
            h = h_emb.view(-1, dim // self.parts, self.parts)
            r = r_emb.view(-1, dim // self.parts, self.parts)
            t = t_emb.view(-1, dim // self.parts, self.parts)

            if self.args.regularization == 'N3':
                h_norm = ((torch.abs(h) ** 2).sum(2) ** 1.5).sum(1)
                r_norm = ((torch.abs(r) ** 2).sum(2) ** 1.5).sum(1)
                t_norm = ((torch.abs(t) ** 2).sum(2) ** 1.5).sum(1)
            else:
                h_norm = ((torch.abs(h) ** self.p).sum(2) ** self.q).sum(1)
                r_norm = ((torch.abs(r) ** self.p).sum(2) ** self.q).sum(1)
                t_norm = ((torch.abs(t) ** self.p).sum(2) ** self.q).sum(1)

            hr_norm = (((torch.abs(h) ** self.p).sum(2) * (torch.abs(r) ** self.p).sum(2)) ** self.q).sum(1)
            rt_norm = (((torch.abs(r) ** self.p).sum(2) * (torch.abs(t) ** self.p).sum(2)) ** self.q).sum(1)
            th_norm = (((torch.abs(t) ** self.p).sum(2) * (torch.abs(h) ** self.p).sum(2)) ** self.q).sum(1)

            x1 = torch.matmul(h, self.W.view(self.parts, -1))
            x2 = torch.matmul(r, self.W.permute(1, 2, 0).contiguous().view(self.parts, -1))
            x3 = torch.matmul(t, self.W.permute(2, 0, 1).contiguous().view(self.parts, -1))

            wh_norm = (((torch.abs(x1) ** self.p).sum(2) / self.parts) ** self.q).sum(1)
            wr_norm = (((torch.abs(x2) ** self.p).sum(2) / self.parts) ** self.q).sum(1)
            wt_norm = (((torch.abs(x3) ** self.p).sum(2) / self.parts) ** self.q).sum(1)

            x1 = torch.matmul(r.unsqueeze(-2), x1.view(-1, dim // self.parts, self.parts, self.parts)).squeeze(-2)
            x2 = torch.matmul(t.unsqueeze(-2), x2.view(-1, dim // self.parts, self.parts, self.parts)).squeeze(-2)
            x3 = torch.matmul(h.unsqueeze(-2), x3.view(-1, dim // self.parts, self.parts, self.parts)).squeeze(-2)

            whr_norm = ((torch.abs(x1) ** self.p).sum(2) ** self.q).sum(1)
            wrt_norm = ((torch.abs(x2) ** self.p).sum(2) ** self.q).sum(1)
            wth_norm = ((torch.abs(x3) ** self.p).sum(2) ** self.q).sum(1)

            if self.args.regularization == 'F2':
                factor1 = torch.mean(h_norm) + torch.mean(r_norm) + torch.mean(t_norm)
                factor2, factor3, factor4 = 0.0, 0.0, 0.0
            elif self.args.regularization == 'N3':
                factor1 = torch.mean(h_norm) + torch.mean(r_norm) + torch.mean(t_norm)
                factor2, factor3, factor4 = 0.0, 0.0, 0.0
            elif self.args.regularization == 'DURA':
                factor1 = torch.mean(h_norm) + torch.mean(t_norm)
                factor2, factor3 = 0.0, 0.0
                factor4 = torch.mean(whr_norm) + torch.mean(wrt_norm)
            elif self.args.regularization == 'IVR':
                factor1 = torch.mean(h_norm) + torch.mean(r_norm) + torch.mean(t_norm)
                factor2 = torch.mean(hr_norm) + torch.mean(rt_norm) + torch.mean(th_norm)
                factor3 = torch.mean(wh_norm) + torch.mean(wr_norm) + torch.mean(wt_norm)
                factor4 = torch.mean(whr_norm) + torch.mean(wrt_norm) + torch.mean(wth_norm)
            else:
                factor1, factor2, factor3, factor4 = 0.0, 0.0, 0.0, 0.0

            loss += self.args.lambda1 * factor1 + self.args.lambda2 * factor2 + self.args.lambda3 * factor3 + self.args.lambda4 * factor4
    
        if self.args.use_prototype:
            proto_loss = self.args.prototype_loss_weight * self.prototype_loss(x, head, rel, tail)
            loss += proto_loss

        if self.args.reg_mag and self.args.snapshot > 0:
            try:
                x_old = self.get_buffer(f'old_data_{self.args.snapshot - 1}_x').to(self.args.gpu)
                num_old_ent = self.kg.snapshots[self.args.snapshot - 1].num_entities
                x_new = x[:num_old_ent]
                
                mag_old = torch.norm(x_old, p=2, dim=1)
                mag_new = torch.norm(x_new, p=2, dim=1)
                
                mag_diff = mag_old - mag_new
                
                mag_loss = torch.where(mag_diff > 0, mag_diff ** 2, torch.zeros_like(mag_diff)).mean()
                
                loss += self.args.reg_mag_weight * mag_loss
            except AttributeError:
                pass

        return loss

    def predict(self, x, head, rel):
        return self.decoder.predict(x, self.relation_embedding, head, rel, self.kg)


    #=========== Continual Learning ===========#

    def snapshot_post_processing(self):
        super().snapshot_post_processing()
        if self.args.gcn.lower() == 'myrgcn':
            # Perform a forward pass without gradients to update the history
            with torch.no_grad():
                edge_index = self.kg.snapshots[self.args.snapshot].edge_index.to(self.args.gpu)
                edge_type = self.kg.snapshots[self.args.snapshot].edge_type.to(self.args.gpu)
                x = self.entity_embedding.weight
                
                for i, conv in enumerate(self.convs):
                    if self.args.use_residual:
                        res = x

                    # update history before overriding x with the output
                    conv.update_history(x, edge_index, edge_type)
                    
                    x = conv(edge_index=edge_index, edge_type=edge_type, x=x)
                    
                    if self.args.use_residual:
                        x = torch.mean(torch.stack([x, res], dim=0), dim=0)
                    
                    if i < self.args.num_layers - 1:
                        x = self.activ_func(x)
                        # No dropout during post processing

    # Done 
    # Weight Regularization 할 거면 해당 내용 추가해야 됨 
    def store_old_parameters(self):
        if self.args.use_prototype:
            # Calculate x for prototype embedding
            edge_index = self.kg.snapshots[self.args.snapshot].edge_index
            edge_type = self.kg.snapshots[self.args.snapshot].edge_type
            x = self.forward(edge_index, edge_type)

            # Calculate prototype embedding
            prototype_embedding_head = torch.zeros(self.kg.snapshots[self.args.snapshot].num_relations, self.args.emb_dim).to(self.args.gpu)
            prototype_embedding_tail = torch.zeros(self.kg.snapshots[self.args.snapshot].num_relations, self.args.emb_dim).to(self.args.gpu)
            for r in range(self.kg.snapshots[self.args.snapshot].num_relations):
                if hasattr(self, 'prototype_list_head') and self.prototype_list_head is not None and len(self.prototype_list_head[r]) > 0:
                    prototype_embedding_head[r] = x[self.prototype_list_head[r]].mean(dim=0)
                if hasattr(self, 'prototype_list_tail') and self.prototype_list_tail is not None and len(self.prototype_list_tail[r]) > 0:
                    prototype_embedding_tail[r] = x[self.prototype_list_tail[r]].mean(dim=0)

            # Save prototype embedding
            self.register_buffer(f'old_data_{self.args.snapshot}_prototype_embedding_head', prototype_embedding_head.clone().detach())
            self.register_buffer(f'old_data_{self.args.snapshot}_prototype_embedding_tail', prototype_embedding_tail.clone().detach())

        for name, param in self.named_parameters():
            name = name.replace('.', '_')
            if param.requires_grad:
                value = param.data
                # self.register_buffer(
                #     f'old_data_{name}', value.clone().detach()
                # )
                self.register_buffer('old_data_{}_{}'.format(self.args.snapshot, name), value.clone().detach())

    # Done 
    def switch_snapshot(self):
        if not self.args.train_from_scratch:
            self.store_old_parameters()

            new_num_entities_emb = self.kg.snapshots[self.args.snapshot + 1].num_entities
            new_num_relations_emb = self.kg.snapshots[self.args.snapshot + 1].num_relations
            new_num_relations_conv = self.kg.snapshots[self.args.snapshot + 1].num_relations

            num_entities_emb = self.kg.snapshots[self.args.snapshot].num_entities
            num_relations_emb = self.kg.snapshots[self.args.snapshot].num_relations
            num_relations_conv = self.kg.snapshots[self.args.snapshot].num_relations
            new_num_relations_conv = self.kg.snapshots[self.args.snapshot + 1].num_relations

            if not self.args.inverse:
                num_relations_conv *= 2
                new_num_relations_conv *= 2

            new_ent_embeddings, new_rel_embeddings, new_conv_weights = self.expand_param_size(new_num_entities_emb, new_num_relations_emb, new_num_relations_conv)

            # Embedding 수정 
            if self.args.transfer_x_to_ent:
                x = self.get_buffer(f'old_data_{self.args.snapshot}_x').to(self.args.gpu)
                new_ent_embeddings[:num_entities_emb] = torch.nn.Parameter(x).to(self.args.gpu)
            else:
                new_ent_embeddings[:num_entities_emb] = torch.nn.Parameter(self.entity_embedding.weight.data).to(self.args.gpu)
            new_rel_embeddings[:num_relations_emb] = torch.nn.Parameter(self.relation_embedding.data).to(self.args.gpu)

            self.entity_embedding.weight = torch.nn.Parameter(new_ent_embeddings).to(self.args.gpu)
            if getattr(self.args, 'freeze_raw_entities', False):
                self.entity_embedding.weight.register_hook(self.freeze_raw_entities_hook)
            self.relation_embedding = torch.nn.Parameter(new_rel_embeddings).to(self.args.gpu)

            # RGCNConvLayer 수정 
            for i, conv in enumerate(self.convs):
                new_conv_weights[i][:num_relations_conv, :, :, :] = conv.weight.data
                conv.weight = torch.nn.Parameter(new_conv_weights[i])
                conv.num_relations = new_num_relations_conv
        else:
            new_num_entities_emb = self.kg.snapshots[self.args.snapshot + 1].num_entities
            new_num_relations_emb = self.kg.snapshots[self.args.snapshot + 1].num_relations
            new_num_relations_conv = self.kg.snapshots[self.args.snapshot + 1].num_relations

            if not self.args.inverse:
                new_num_relations_conv *= 2
            
            self.entity_embedding = nn.Embedding(new_num_entities_emb, self.args.emb_dim)
            if getattr(self.args, 'freeze_raw_entities', False):
                self.entity_embedding.weight.register_hook(self.freeze_raw_entities_hook)
            
            if self.args.sep_rel_emb_dim:
                self.relation_embedding = nn.Parameter(torch.Tensor(new_num_relations_emb, self.args.emb_dim * 2))
            else:
                self.relation_embedding = nn.Parameter(torch.Tensor(new_num_relations_emb, self.args.emb_dim))
            
            nn.init.xavier_uniform_(self.relation_embedding, gain=nn.init.calculate_gain('relu'))

            self.init_layers(self.args.emb_dim, self.args.hid_dim, new_num_relations_conv)
            
            # self.conv1 = self.conv1.to(self.args.gpu)
            # self.conv2 = self.conv2.to(self.args.gpu)
        

    def expand_param_size(self, new_ent_num, new_rel_emb_num, new_rel_conv_num):
        '''
        Expand the parameters of the model including entity_embedding, relation_embedding, RGCNConv weight
        '''
        # 증가시켜야 되는 거 
        # self.entity_embedding : (num_entities, emb_dim) -> (증가된 num_entities, emb_dim)
        # self.relation_embedding : (num_relations, emb_dim) -> (증가된 num_relations, emb_dim)
        # RGCNConv weight : (num_relations, block_dim, block_emb_dim, block_emb_dim) -> (증가된 num_relations * 2, block_dim, block_emb_dim, block_emb_dim)

        block_emb_dim = int(self.args.emb_dim / self.args.block_dim)
        block_hid_dim = int(self.args.hid_dim / self.args.block_dim)

        entity_embedding = nn.Embedding(new_ent_num, self.args.emb_dim).to(self.args.gpu)
        if self.args.sep_rel_emb_dim:
            relation_embedding = nn.Parameter(torch.Tensor(new_rel_emb_num, self.args.emb_dim * 2)).to(self.args.gpu)
        else:
            relation_embedding = nn.Parameter(torch.Tensor(new_rel_emb_num, self.args.emb_dim)).to(self.args.gpu)
        nn.init.xavier_uniform_(relation_embedding, gain=nn.init.calculate_gain('relu'))

        conv_weights = []
        for i in range(self.args.num_layers):
            in_dim = block_emb_dim if i == 0 else block_hid_dim
            out_dim = block_emb_dim if i == self.args.num_layers - 1 else block_hid_dim
            
            conv_weight = torch.nn.Parameter(torch.Tensor(new_rel_conv_num, self.args.block_dim, in_dim, out_dim)).to(self.args.gpu)
            glorot(conv_weight)
            conv_weights.append(conv_weight.data)
        
        return entity_embedding.weight.data, relation_embedding.data, conv_weights
    
    def embedding(self, stage=None):
        return self.entity_embedding.weight, self.relation_embedding