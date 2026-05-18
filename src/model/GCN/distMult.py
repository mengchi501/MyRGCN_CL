import torch
import torch.nn as nn
import torch.nn.functional as F

from src.parse_args import args
from src.model.decoder import DistMult as DistMultDecoder
from src.model.decoder import TransE
from src.model.GCN.distillRGCN import DistillRGCN

class DistMult(DistillRGCN):
    def __init__(self, args, kg, ss_id=0):
        super(DistMult, self).__init__(args, kg, ss_id)
        # Apply xavier_uniform_ to entity_embedding since DistMult doesn't have GCN layers 
        # to balance the N(0, 1) default PyTorch embedding initialization
        nn.init.xavier_uniform_(self.entity_embedding.weight)

    def forward(self, edge_index=None, edge_type=None):
        # DistMult does not use edge information for embedding updates (no GCN)
        # Just return the current entity embeddings
        x = self.entity_embedding.weight
        
        if getattr(self.args, 'normalize_embeddings', False):
            x = F.normalize(x, p=2, dim=1)
            
        return x

    def switch_snapshot(self):
        if not self.args.train_from_scratch:
            self.store_old_parameters()

            new_num_entities_emb = self.kg.snapshots[self.args.snapshot + 1].num_entities
            new_num_relations_emb = self.kg.snapshots[self.args.snapshot + 1].num_relations
            
            num_entities_emb = self.kg.snapshots[self.args.snapshot].num_entities
            num_relations_emb = self.kg.snapshots[self.args.snapshot].num_relations

            new_ent_embeddings, new_rel_embeddings = self.expand_param_size(new_num_entities_emb, new_num_relations_emb)

            if self.args.transfer_x_to_ent:
                if hasattr(self, f'old_data_{self.args.snapshot}_x'):
                     x = self.get_buffer(f'old_data_{self.args.snapshot}_x').to(self.args.gpu)
                     new_ent_embeddings[:num_entities_emb] = torch.nn.Parameter(x).to(self.args.gpu)
                else:
                    new_ent_embeddings[:num_entities_emb] = torch.nn.Parameter(self.entity_embedding.weight.data).to(self.args.gpu)
            else:
                 new_ent_embeddings[:num_entities_emb] = torch.nn.Parameter(self.entity_embedding.weight.data).to(self.args.gpu)

            new_rel_embeddings[:num_relations_emb] = torch.nn.Parameter(self.relation_embedding.data).to(self.args.gpu)

            self.entity_embedding.weight = torch.nn.Parameter(new_ent_embeddings).to(self.args.gpu)
            self.relation_embedding = torch.nn.Parameter(new_rel_embeddings).to(self.args.gpu)

        else:
            new_num_entities_emb = self.kg.snapshots[self.args.snapshot + 1].num_entities
            new_num_relations_emb = self.kg.snapshots[self.args.snapshot + 1].num_relations

            self.entity_embedding = nn.Embedding(new_num_entities_emb, self.args.emb_dim)
            nn.init.xavier_uniform_(self.entity_embedding.weight)
            
            if getattr(self.args, 'sep_rel_emb_dim', False):
                self.relation_embedding = nn.Parameter(torch.Tensor(new_num_relations_emb, self.args.emb_dim * 2))
            else:
                self.relation_embedding = nn.Parameter(torch.Tensor(new_num_relations_emb, self.args.emb_dim))
            
            nn.init.xavier_uniform_(self.relation_embedding, gain=nn.init.calculate_gain('relu'))
            
            self.init_decoder()

    def expand_param_size(self, new_ent_num, new_rel_emb_num):
        entity_embedding = nn.Embedding(new_ent_num, self.args.emb_dim).to(self.args.gpu)
        nn.init.xavier_uniform_(entity_embedding.weight)
        if getattr(self.args, 'sep_rel_emb_dim', False):
            relation_embedding = nn.Parameter(torch.Tensor(new_rel_emb_num, self.args.emb_dim * 2)).to(self.args.gpu)
        else:
            relation_embedding = nn.Parameter(torch.Tensor(new_rel_emb_num, self.args.emb_dim)).to(self.args.gpu)
        nn.init.xavier_uniform_(relation_embedding, gain=nn.init.calculate_gain('relu'))

        return entity_embedding.weight.data, relation_embedding.data
