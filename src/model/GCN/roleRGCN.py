import torch
import torch.nn as nn
import torch.nn.functional as F
from src.model.GCN.distillRGCN import DistillRGCN

from torch_geometric.nn.conv import MessagePassing, RGCNConv, FastRGCNConv, GCNConv
from torch_geometric.utils import add_self_loops, degree
from torch_geometric.nn.inits import glorot, zeros


class RoleRGCN(DistillRGCN):
    def __init__(self, args, kg, ss_id=0):
        super(RoleRGCN, self).__init__(args, kg, ss_id)
        
        self.role = {}
        self.set_role()

        num_relations = self.kg.snapshots[ss_id].num_relations
        self.role_mlp = nn.Sequential(
            nn.Linear(num_relations, self.args.emb_dim),
            nn.ReLU(),
            nn.Linear(self.args.emb_dim, self.args.emb_dim)
        )

    # def init_layers(self, emb_dim, hid_dim, num_relations_conv):
    #     if self.args.gcn.lower() == 'fastrgcn':
    #         self.conv1 = FastRGCNConv(in_channels=emb_dim, 
    #                             out_channels=hid_dim, 
    #                             num_relations=num_relations_conv,
    #                             num_blocks=self.args.block_dim)
    #         self.conv2 = FastRGCNConv(in_channels=hid_dim, 
    #                             # out_channels=emb_dim // 2, 
    #                             out_channels=emb_dim,
    #                             num_relations=num_relations_conv,
    #                             num_blocks=self.args.block_dim)
        
    #     if self.args.activ_func == 'relu':
    #         self.activ_func = F.relu
    #     else:
    #         self.activ_func = F.relu

    def pre_snapshot(self):
        if self.args.snapshot > 0:
            self.update_role()

    def set_role(self):
        edge_index = self.kg.snapshots[self.args.snapshot].edge_index
        edge_type = self.kg.snapshots[self.args.snapshot].edge_type
        
        ent_num = self.kg.snapshots[self.args.snapshot].num_entities

        for e in range(ent_num):
            src = edge_index[0] == e
            dst = edge_index[1] == e
            idx = src | dst

            relations = torch.unique(edge_type[idx])
            self.role[e] = relations

    def update_role(self):
        edge_index = self.kg.snapshots[self.args.snapshot].edge_index
        edge_type = self.kg.snapshots[self.args.snapshot].edge_type
        
        ent_num = self.kg.snapshots[self.args.snapshot].num_entities

        for e in range(ent_num):
            src = edge_index[0] == e
            dst = edge_index[1] == e
            idx = src | dst

            if e in self.role.keys():
                relations = torch.unique(torch.concat([edge_type[idx], self.role[e]]))
            else:
                relations = torch.unique(edge_type[idx])
            self.role[e] = relations
    

    # def forward(self, edge_index, edge_type):
    #     rgcn_emb = super().forward(edge_index, edge_type) # (num_entities, emb_dim)
    #     role_emb = torch.zeros(self.kg.snapshots[self.args.snapshot].num_entities, self.args.emb_dim, device=rgcn_emb.device) # (num_entities, emb_dim)
    #     for e in self.role.keys():
    #         role_emb[e] = torch.mean(self.relation_embedding[self.role[e]], dim=0)
        
    #     # final_emb = torch.concat([rgcn_emb, role_emb], dim=1) # (num_entities, 2 * emb_dim)
    #     final_emb = 0.5 * rgcn_emb + 0.5 * role_emb # (num_entities, emb_dim)
    #     return final_emb

    # def forward(self, edge_index, edge_type):
    #     rgcn_emb = super().forward(edge_index, edge_type) # (num_entities, emb_dim // 2)
    #     role_emb = torch.zeros(self.kg.snapshots[self.args.snapshot].num_entities, self.args.emb_dim // 2, device=rgcn_emb.device) # (num_entities, emb_dim // 2)

    #     processed_rel_emb = self.role_embedding_layer(self.relation_embedding)
    #     # processed_rel_emb = self.activ_func(processed_rel_emb) # (num_relations, emb_dim // 2)

    #     for e in self.role.keys():
    #         role_emb[e] = torch.mean(processed_rel_emb[self.role[e]], dim=0)
        
    #     final_emb = torch.concat([rgcn_emb, role_emb], dim=1) # (num_entities, emb_dim)
    #     # final_emb = 0.5 * rgcn_emb + 0.5 * role_emb # (num_entities, emb_dim)
    #     return final_emb

    # def forward_old(self, edge_index, edge_type):
    #     rgcn_emb = super().forward(edge_index, edge_type) # (num_entities, emb_dim)
    #     role_emb = torch.zeros(self.kg.snapshots[self.args.snapshot].num_entities, self.args.emb_dim, device=rgcn_emb.device) # (num_entities, emb_dim)

    #     for e in self.role.keys():
    #         role_emb[e] = torch.mean(self.relation_embedding[self.role[e]], dim=0)
        
    #     final_emb = torch.concat([rgcn_emb, role_emb], dim=1) # (num_entities, 2 * emb_dim)

    #     return final_emb

    def forward(self, edge_index, edge_type):
        rgcn_emb = super().forward(edge_index, edge_type) # (num_entities, emb_dim)
        
        num_ent = self.kg.snapshots[self.args.snapshot].num_entities
        input_dim = self.role_mlp[0].in_features
        role_multi_hot = torch.zeros(num_ent, input_dim, device=rgcn_emb.device)

        for e, rels in self.role.items():
            if e < num_ent:
                valid_rels = rels[rels < input_dim]
                role_multi_hot[e, valid_rels] = 1.0
        
        role_emb = self.role_mlp(role_multi_hot) # (num_entities, emb_dim)
        
        final_emb = torch.cat([rgcn_emb, role_emb], dim=1) # (num_entities, 2 * emb_dim)

        return final_emb

    def role_weight_reg_loss(self):
        # Regularize role_mlp[0] (expanded layer)
        old_role_mlp_0_weight = self.get_buffer(f'old_data_{self.args.snapshot - 1}_role_mlp_0_weight').to(self.args.gpu)
        old_role_mlp_0_bias = self.get_buffer(f'old_data_{self.args.snapshot - 1}_role_mlp_0_bias').to(self.args.gpu)
        
        # Slice current weight to match old weight dimensions (in case of expansion)
        current_weight_0 = self.role_mlp[0].weight
        out_features, in_features = old_role_mlp_0_weight.shape
        loss_0_weight = F.mse_loss(current_weight_0[:, :in_features], old_role_mlp_0_weight)
        loss_0_bias = F.mse_loss(self.role_mlp[0].bias, old_role_mlp_0_bias)

        # Regularize role_mlp[2] (fixed layer)
        old_role_mlp_2_weight = self.get_buffer(f'old_data_{self.args.snapshot - 1}_role_mlp_2_weight').to(self.args.gpu)
        old_role_mlp_2_bias = self.get_buffer(f'old_data_{self.args.snapshot - 1}_role_mlp_2_bias').to(self.args.gpu)
        
        loss_2_weight = F.mse_loss(self.role_mlp[2].weight, old_role_mlp_2_weight)
        loss_2_bias = F.mse_loss(self.role_mlp[2].bias, old_role_mlp_2_bias)

        return loss_0_weight + loss_0_bias + loss_2_weight + loss_2_bias

    def loss(self, x, head, rel, tail, label):
        # if self.args.snapshot > 0:
        #     role_weight_reg_loss = self.args.regular_weight * self.role_weight_reg_loss()
        #     return super().loss(x, head, rel, tail, label) + role_weight_reg_loss
        # else:
        #     return super().loss(x, head, rel, tail, label)
        return super().loss(x, head, rel, tail, label)

    # def expand_param_size(self, new_ent_num, new_rel_emb_num, new_rel_conv_num):
    #     '''
    #     Expand the parameters of the model including entity_embedding, relation_embedding, RGCNConv weight
    #     '''
    #     block_emb_dim = int(self.args.emb_dim / self.args.block_dim)
    #     block_hid_dim = int(self.args.hid_dim / self.args.block_dim)

    #     entity_embedding = nn.Embedding(new_ent_num, self.args.emb_dim).to(self.args.gpu)
    #     relation_embedding = nn.Parameter(torch.Tensor(new_rel_emb_num, self.args.emb_dim)).to(self.args.gpu)
    #     nn.init.xavier_uniform_(relation_embedding, gain=nn.init.calculate_gain('relu'))

    #     conv1_weight = torch.nn.Parameter(torch.Tensor(new_rel_conv_num, self.args.block_dim, block_emb_dim, block_hid_dim)).to(self.args.gpu)
    #     conv2_weight = torch.nn.Parameter(torch.Tensor(new_rel_conv_num, self.args.block_dim, block_hid_dim, block_emb_dim // 2)).to(self.args.gpu)

    #     # torch_geometric.nn.conv.RGCN 에 정의된 초기화 방식에 따라 glorot으로 initialize 
    #     glorot(conv1_weight)
    #     glorot(conv2_weight)
        
    #     return entity_embedding.weight.data, relation_embedding.data, conv1_weight.data, conv2_weight.data

    def switch_snapshot(self):
        super().switch_snapshot()

        # Expand role_mlp
        next_ss_id = self.args.snapshot + 1
        new_num_relations = self.kg.snapshots[next_ss_id].num_relations
        
        old_weight = self.role_mlp[0].weight.data
        out_features, in_features = old_weight.shape
        
        print(f'in_features: {in_features}, out_features: {out_features}')

        # Create new linear layer (default initialization)
        new_layer = nn.Linear(new_num_relations, out_features).to(self.args.gpu)
        
        # Copy old weights into the new layer
        new_layer.weight.data[:, :in_features] = self.role_mlp[0].weight.data
        new_layer.bias.data = self.role_mlp[0].bias.data

        # Replace the layer
        self.role_mlp[0] = new_layer