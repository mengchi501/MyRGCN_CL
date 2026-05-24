import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import time
import numpy as np

from src.model.GCN.RGCN import RGCN

CUDA = torch.cuda.is_available()


class SpecialSpmmFunctionFinal(torch.autograd.Function):
    """Special function for only sparse region backpropagation layer."""
    @staticmethod
    def forward(ctx, edge, edge_w, N, E, out_features):
        a = torch.sparse_coo_tensor(
            edge, edge_w, torch.Size([N, N, out_features]))
        b = torch.sparse.sum(a, dim=1)
        ctx.N = b.shape[0]
        ctx.outfeat = b.shape[1]
        ctx.E = E
        ctx.indices = a._indices()[0, :]

        return b.to_dense()

    @staticmethod
    def backward(ctx, grad_output):
        grad_values = None
        if ctx.needs_input_grad[1]:
            edge_sources = ctx.indices

            if CUDA:
                edge_sources = edge_sources.cuda()

            grad_values = grad_output[edge_sources]
        return None, grad_values, None, None, None


class SpecialSpmmFinal(nn.Module):
    def forward(self, edge, edge_w, N, E, out_features):
        return SpecialSpmmFunctionFinal.apply(edge, edge_w, N, E, out_features)


class SpGraphAttentionLayer(nn.Module):
    """
    Sparse version GAT layer, similar to https://arxiv.org/abs/1710.10903
    """

    def __init__(self, num_nodes, in_features, out_features, nrela_dim, dropout, alpha, concat=True):
        super(SpGraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_nodes = num_nodes
        self.alpha = alpha
        self.concat = concat
        self.nrela_dim = nrela_dim

        self.a = nn.Parameter(torch.zeros(
            size=(out_features, 2 * in_features + nrela_dim)))
        nn.init.xavier_normal_(self.a.data, gain=1.414)
        self.a_2 = nn.Parameter(torch.zeros(size=(1, out_features)))
        nn.init.xavier_normal_(self.a_2.data, gain=1.414)

        self.dropout = nn.Dropout(dropout)
        self.leakyrelu = nn.LeakyReLU(self.alpha)
        self.special_spmm_final = SpecialSpmmFinal()

    def forward(self, input, edge, edge_embed, edge_list_nhop, edge_embed_nhop):
        N = input.size()[0]

        # Self-attention on the nodes - Shared attention mechanism
        edge = torch.cat((edge[:, :], edge_list_nhop[:, :]), dim=1)
        edge_embed = torch.cat(
            (edge_embed[:, :], edge_embed_nhop[:, :]), dim=0)

        edge_h = torch.cat(
            (input[edge[0, :], :], input[edge[1, :], :], edge_embed[:, :]), dim=1).t()
        # edge_h: (2*in_dim + nrela_dim) x E

        edge_m = self.a.mm(edge_h)
        # edge_m: D * E

        powers = -self.leakyrelu(self.a_2.mm(edge_m).squeeze(0))
        edge_e = torch.exp(powers).unsqueeze(1)
        assert not torch.isnan(edge_e).any()
        # edge_e: E

        e_rowsum = self.special_spmm_final(
            edge, edge_e, N, edge_e.shape[0], 1)
        e_rowsum[e_rowsum == 0.0] = 1e-12

        edge_e = edge_e.squeeze(1)

        edge_e = self.dropout(edge_e)
        # edge_e: E

        edge_w = (edge_e * edge_m).t()
        # edge_w: E * D

        h_prime = self.special_spmm_final(
            edge, edge_w, N, edge_w.shape[0], self.out_features)

        assert not torch.isnan(h_prime).any()
        h_prime = h_prime.div(e_rowsum)

        assert not torch.isnan(h_prime).any()
        if self.concat:
            return F.elu(h_prime)
        else:
            return h_prime

    def __repr__(self):
        return self.__class__.__name__ + ' (' + str(self.in_features) + ' -> ' + str(self.out_features) + ')'


class SpGAT(nn.Module):
    def __init__(self, num_nodes, nfeat, nhid, relation_dim, dropout, alpha, nheads):
        super(SpGAT, self).__init__()
        self.dropout = dropout
        self.dropout_layer = nn.Dropout(self.dropout)
        self.attentions = [SpGraphAttentionLayer(num_nodes, nfeat,
                                                 nhid,
                                                 relation_dim,
                                                 dropout=dropout,
                                                 alpha=alpha,
                                                 concat=True)
                           for _ in range(nheads)]

        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)

        self.W = nn.Parameter(torch.zeros(size=(relation_dim, nheads * nhid)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)

        self.out_att = SpGraphAttentionLayer(num_nodes, nhid * nheads,
                                             nheads * nhid, nheads * nhid,
                                             dropout=dropout,
                                             alpha=alpha,
                                             concat=False)

    def forward(self, Corpus_, batch_inputs, entity_embeddings, relation_embed,
                edge_list, edge_type, edge_embed, edge_list_nhop, edge_type_nhop):
        x = entity_embeddings

        if edge_type_nhop.size(0) > 0:
            edge_embed_nhop = relation_embed[edge_type_nhop[:, 0]] + relation_embed[edge_type_nhop[:, 1]]
        else:
            edge_embed_nhop = torch.empty((0, relation_embed.size(1)), dtype=relation_embed.dtype, device=relation_embed.device)

        x = torch.cat([att(x, edge_list, edge_embed, edge_list_nhop, edge_embed_nhop)
                       for att in self.attentions], dim=1)
        x = self.dropout_layer(x)

        out_relation_1 = relation_embed.mm(self.W)

        edge_embed = out_relation_1[edge_type]
        if edge_type_nhop.size(0) > 0:
            edge_embed_nhop = out_relation_1[edge_type_nhop[:, 0]] + out_relation_1[edge_type_nhop[:, 1]]
        else:
            edge_embed_nhop = torch.empty((0, out_relation_1.size(1)), dtype=out_relation_1.dtype, device=out_relation_1.device)

        x = F.elu(self.out_att(x, edge_list, edge_embed,
                               edge_list_nhop, edge_embed_nhop))
        return x, out_relation_1


class SpKBGATModified(RGCN):
    def __init__(self, args, kg, ss_id=0):
        super(SpKBGATModified, self).__init__(args, kg, ss_id)

    def init_layers(self, emb_dim, hid_dim, num_relations_conv):
        self.num_nodes = self.kg.snapshots[0].num_entities
        self.entity_in_dim = emb_dim
        
        self.nheads_GAT = getattr(self.args, 'nheads_GAT', [2, 2])
        self.drop_GAT = getattr(self.args, 'drop_GAT', 0.3)
        self.alpha = getattr(self.args, 'alpha', 0.2)
        
        # Ensure nheads * entity_out_dim = emb_dim
        self.entity_out_dim_1 = emb_dim // self.nheads_GAT[0]
        self.nheads_GAT_1 = self.nheads_GAT[0]
        
        self.relation_dim = emb_dim

        self.sparse_gat_1 = SpGAT(self.num_nodes, self.entity_in_dim, self.entity_out_dim_1, self.relation_dim,
                                  self.drop_GAT, self.alpha, self.nheads_GAT_1)

        self.W_entities = nn.Parameter(torch.zeros(
            size=(self.entity_in_dim, self.entity_out_dim_1 * self.nheads_GAT_1)))
        nn.init.xavier_uniform_(self.W_entities.data, gain=1.414)

    def get_2hop_edges(self, edge_index, edge_type):
        if not getattr(self.args, 'use_2hop', False):
            edge_list_nhop = torch.empty((2, 0), dtype=torch.long, device=edge_index.device)
            edge_type_nhop = torch.empty((0, 2), dtype=torch.long, device=edge_index.device)
            return edge_list_nhop, edge_type_nhop

        middle_nodes = torch.unique(edge_index[1])
        nhop_src = []
        nhop_dst = []
        nhop_r1 = []
        nhop_r2 = []
        
        for v in middle_nodes:
            in_idx = torch.where(edge_index[1] == v)[0]
            out_idx = torch.where(edge_index[0] == v)[0]
            
            if len(in_idx) > 0 and len(out_idx) > 0:
                if len(in_idx) > 5:
                    in_idx = in_idx[torch.randperm(len(in_idx))[:5]]
                if len(out_idx) > 5:
                    out_idx = out_idx[torch.randperm(len(out_idx))[:5]]
                    
                grid_in, grid_out = torch.meshgrid(in_idx, out_idx, indexing='ij')
                grid_in = grid_in.reshape(-1)
                grid_out = grid_out.reshape(-1)
                
                nhop_src.append(edge_index[0, grid_in])
                nhop_dst.append(edge_index[1, grid_out])
                nhop_r1.append(edge_type[grid_in])
                nhop_r2.append(edge_type[grid_out])
                
        if len(nhop_src) > 0:
            edge_list_nhop = torch.stack([torch.cat(nhop_dst), torch.cat(nhop_src)], dim=0)
            edge_type_nhop = torch.stack([torch.cat(nhop_r2), torch.cat(nhop_r1)], dim=1)
        else:
            edge_list_nhop = torch.empty((2, 0), dtype=torch.long, device=edge_index.device)
            edge_type_nhop = torch.empty((0, 2), dtype=torch.long, device=edge_index.device)
            
        return edge_list_nhop, edge_type_nhop

    def forward(self, edge_index, edge_type):
        edge_list_nhop, edge_type_nhop = self.get_2hop_edges(edge_index, edge_type)

        x = F.normalize(self.entity_embedding.weight, p=2, dim=1)
        edge_embed = self.relation_embedding[edge_type]

        out_entity_1, out_relation_1 = self.sparse_gat_1(
            None, None, x, self.relation_embedding,
            edge_index, edge_type, edge_embed, edge_list_nhop, edge_type_nhop)

        entities_upgraded = self.entity_embedding.weight.mm(self.W_entities)
        out_entity_1 = entities_upgraded + out_entity_1
        out_entity_1 = F.normalize(out_entity_1, p=2, dim=1)

        if getattr(self.args, 'use_selective_embeddings', False) and hasattr(self, 'raw_entities') and len(self.raw_entities) > 0:
            mask = torch.zeros(out_entity_1.size(0), dtype=torch.bool, device=out_entity_1.device)
            mask[self.raw_entities] = True
            out_entity_1 = torch.where(mask.unsqueeze(1), self.entity_embedding.weight, out_entity_1)

        return out_entity_1

    def loss(self, x, head, rel, tail, label, sample_edge_index=None, sample_edge_type=None):
        rel_emb = self.relation_embedding[:self.kg.snapshots[self.args.snapshot].num_relations, :].mm(self.sparse_gat_1.W)
        loss = self.decoder.loss(x[:self.kg.snapshots[self.args.snapshot].num_entities, :], rel_emb, head, rel, tail, label) + self.args.penalty * self.reg_loss(x)
        return loss

    def predict(self, x, head, rel):
        rel_emb = self.relation_embedding[:self.kg.snapshots[self.args.snapshot_test].num_relations, :].mm(self.sparse_gat_1.W)
        return self.decoder.predict(x[:self.kg.snapshots[self.args.snapshot_test].num_entities, :], rel_emb, head, rel, self.kg)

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

            new_ent_embeddings, new_rel_embeddings, _ = self.expand_param_size(new_num_entities_emb, new_num_relations_emb, new_num_relations_conv)

            if getattr(self.args, 'transfer_x_to_ent', False):
                x = self.get_buffer(f'old_data_{self.args.snapshot}_x').to(self.args.gpu)
                new_ent_embeddings[:num_entities_emb] = torch.nn.Parameter(x).to(self.args.gpu)
            else:
                new_ent_embeddings[:num_entities_emb] = torch.nn.Parameter(self.entity_embedding.weight.data).to(self.args.gpu)
            new_rel_embeddings[:num_relations_emb] = torch.nn.Parameter(self.relation_embedding.data).to(self.args.gpu)

            self.entity_embedding.weight = torch.nn.Parameter(new_ent_embeddings).to(self.args.gpu)
            if getattr(self.args, 'freeze_raw_entities', False):
                self.entity_embedding.weight.register_hook(self.freeze_raw_entities_hook)
            self.relation_embedding = torch.nn.Parameter(new_rel_embeddings).to(self.args.gpu)
        else:
            new_num_entities_emb = self.kg.snapshots[self.args.snapshot + 1].num_entities
            new_num_relations_emb = self.kg.snapshots[self.args.snapshot + 1].num_relations

            self.entity_embedding = nn.Embedding(new_num_entities_emb, self.args.emb_dim)
            if getattr(self.args, 'freeze_raw_entities', False):
                self.entity_embedding.weight.register_hook(self.freeze_raw_entities_hook)
            
            if getattr(self.args, 'sep_rel_emb_dim', False):
                self.relation_embedding = nn.Parameter(torch.Tensor(new_num_relations_emb, self.args.emb_dim * 2))
            else:
                self.relation_embedding = nn.Parameter(torch.Tensor(new_num_relations_emb, self.args.emb_dim))
            
            nn.init.xavier_uniform_(self.relation_embedding, gain=nn.init.calculate_gain('relu'))

    def expand_param_size(self, new_ent_num, new_rel_emb_num, new_rel_conv_num):
        entity_embedding = nn.Embedding(new_ent_num, self.args.emb_dim).to(self.args.gpu)
        if getattr(self.args, 'sep_rel_emb_dim', False):
            relation_embedding = nn.Parameter(torch.Tensor(new_rel_emb_num, self.args.emb_dim * 2)).to(self.args.gpu)
        else:
            relation_embedding = nn.Parameter(torch.Tensor(new_rel_emb_num, self.args.emb_dim)).to(self.args.gpu)
        nn.init.xavier_uniform_(relation_embedding, gain=nn.init.calculate_gain('relu'))

        return entity_embedding.weight.data, relation_embedding.data, []
