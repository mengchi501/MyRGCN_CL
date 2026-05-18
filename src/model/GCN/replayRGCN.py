import torch

from tqdm import tqdm

from src.model.GCN.RGCN import RGCN
from src.utils import build_edge_index
from src.replay_utils import *

class ReplayRGCN(RGCN):
    def __init__(self, args, kg, ss_id=0):
        super(ReplayRGCN, self).__init__(args, kg, ss_id)

    def combine(self):
        '''
        Combine the graph which is newly given in the current task and the reduced graph which is passed from the previous task 

        Variables
        ------------------
        edge_index_new : list 
            edge_index which is newly given in the current task 
        edge_type_new : list
            edge_type which is newly given in the current task 
        edge_index_reduced : list
            edge_index of the reduced graph from the last task 
        edge_type_reduced : list
            edge_type of the reduced graph from the last task 

        Returns
        ------------------
        edge_index_combined : list
            edge_index of the combined graph of newly given graph & reduced graph
        edge_type_combined : list
            edge_type of the combined graph of newly given graph & reduced graph
        '''
        if self.args.snapshot == 0:
            num_entities = self.kg.num_entities
            num_relations = self.kg.num_relations
            edge_index = self.kg.snapshots[self.args.snapshot].edge_index
            edge_type = self.kg.snapshots[self.args.snapshot].edge_type

            self.kg.store_combined_snapshot(0, num_entities, num_relations, edge_index, edge_type)
            return

        edge_index_new = self.kg.snapshots[self.args.snapshot].edge_index
        edge_type_new = self.kg.snapshots[self.args.snapshot].edge_type
        edge_index_reduced = self.kg.reduced_snapshots[self.args.snapshot - 1].edge_index
        edge_type_reduced = self.kg.reduced_snapshots[self.args.snapshot - 1].edge_type

        combined_num_entities = self.kg.num_entities
        combined_num_relations = self.kg.num_relations
        # edge_index_combined = torch.concat([edge_index_reduced, edge_index_new], dim=1)
        # edge_type_combined = torch.concat([edge_type_reduced, edge_type_new])
        edge_index_combined = torch.concat([edge_index_new, edge_index_reduced], dim=1)
        edge_type_combined = torch.concat([edge_type_new, edge_type_reduced])

        self.kg.store_combined_snapshot(self.args.snapshot, combined_num_entities, combined_num_relations, edge_index_combined, edge_type_combined)

    def reduce(self):
        '''
        Reduce the given graph(either the graph from first snapshot OR the combined graph of the current snapshot) by creating clusters(super nodes)
        Based on the similarity between the entities connected by edges, we will aggregate the similar nodes and create a super node
        '''

        embeddings = self.entity_embedding.weight
        # edge_index = self.kg.combined_snapshots[self.args.snapshot].edge_index
        # edge_type = self.kg.combined_snapshots[self.args.snapshot].edge_type
        edge_index = self.kg.snapshots[self.args.snapshot].edge_index # 새로 주어진 graph에 대해서만 reduce 수행하도록 
        edge_type = self.kg.snapshots[self.args.snapshot].edge_type

        # if self.args.snapshot == 0:
            # N = self.kg.snapshots[0].num_entities
        # else:
            # N = self.kg.combined_snapshots[0].num_entities
        N = self.kg.snapshots[self.args.snapshot].num_entities

        if self.args.simple:
            cluster2node = merge_nodes_simple(N, self.kg.snapshots[self.args.snapshot].importance, edge_index)
            cluster_embeddings = self.get_cluster_embedding_simple(cluster2node)
        else:
            cluster2node = merge_nodes_true(N, self.kg.snapshots[self.args.snapshot].importance, edge_index)
            cluster_embeddings, cluster_weights = self.get_cluster_embedding_true(cluster2node)
            self.kg.reduced_snapshots[self.args.snapshot].cluster_weights = cluster_weights
        
        self.kg.reduced_snapshots[self.args.snapshot].cluster_embeddings = cluster_embeddings
        
    def add_clusters_true(self):
        new_edge_h, new_edge_r, new_edge_t = [], [], []
        
        cluster_id = self.kg.snapshots[self.args.snapshot + 1].num_entities
        rel_id = self.kg.snapshots[self.args.snapshot + 1].num_relations

        for entity in self.kg.reduced_snapshots[self.args.snapshot].cluster_embeddings.keys():
            new_edge_h.append(cluster_id)
            new_edge_t.append(entity)
            new_edge_r.append(rel_id)

            embedding = self.kg.reduced_snapshots[self.args.snapshot].cluster_embeddings[entity]
            weights = [self.kg.reduced_snapshots[self.args.snapshot].cluster_weights[i][entity] for i in range(self.args.num_layers)]

            with torch.no_grad():
                self.entity_embedding.weight[cluster_id].copy_(embedding)
                for i in range(self.args.num_layers):
                    self.convs[i].weight[rel_id].copy_(weights[i])
                if not self.args.only_provide:
                    for i in range(self.args.num_layers):
                        self.convs[i].weight[rel_id + 1].copy_(weights[i])

            cluster_id += 1
            if self.args.only_provide:
                rel_id += 1
            else:
                rel_id += 2

        if self.args.only_provide:
            new_edge_index = torch.LongTensor([new_edge_h, new_edge_t]).to(self.args.gpu)
            new_edge_type = torch.LongTensor(new_edge_r).to(self.args.gpu)
        else:
            new_edge_index = build_edge_index(new_edge_h, new_edge_t).to(self.args.gpu)
            new_edge_type = torch.cat(
                [torch.LongTensor(new_edge_r), torch.LongTensor(new_edge_r) + 1]).to(self.args.gpu)
        
        self.kg.reduced_snapshots[self.args.snapshot].edge_index = new_edge_index
        self.kg.reduced_snapshots[self.args.snapshot].edge_type = new_edge_type

    def add_clusters_simple(self):
        new_edge_h, new_edge_r, new_edge_t = [], [], []
        
        cluster_id = self.kg.snapshots[self.args.snapshot + 1].num_entities
        rel_id = self.kg.snapshots[self.args.snapshot + 1].num_relations

        for entity, embedding in self.kg.reduced_snapshots[self.args.snapshot].cluster_embeddings.items():
            new_edge_h.append(entity)
            new_edge_t.append(cluster_id)
            new_edge_r.append(rel_id)

            with torch.no_grad():
                self.entity_embedding.weight[cluster_id].copy_(embedding)
            # self.relation_embedding[cluster_id] # 일단은 random init, 학습 과정에서 배우도록 해보자 

            cluster_id += 1
            if self.args.only_provide:
                rel_id += 1
            else:
                rel_id += 2

        new_edge_index = build_edge_index(new_edge_h, new_edge_t).to(self.args.gpu)
        new_edge_type = torch.cat(
            [torch.LongTensor(new_edge_r), torch.LongTensor(new_edge_r) + 1]).to(self.args.gpu)
        
        self.kg.reduced_snapshots[self.args.snapshot].edge_index = new_edge_index
        self.kg.reduced_snapshots[self.args.snapshot].edge_type = new_edge_type


    def add_clusters(self, cluster2node):
        '''
        Add cluster information including embeddings, # of entities etc. to the KnowledgeGraph & RGCN 

        Parameters
        ------------------
        cluster2node : list
            contains the member nodes of each cluster, (# of clusters, # of members per cluster)
        ''' 
        cluster_embeddings = self.get_cluster_embedding(self.kg.snapshots[self.args.snapshot].edge_index, cluster2node) # combined graph(reduce되기 이전의 graph)의 edge_index가 들어가야 됨 

        num_clusters = len(cluster2node)

        ori_ent_emb_num = self.kg.snapshots[self.args.snapshot].num_entities
        # new_ent_emb_num = self.kg.snapshots[self.args.snapshot].num_entities + num_clusters
        new_ent_emb_num = self.kg.reduced_snapshots[self.args.snapshot].num_entities
        ori_rel_conv_num = self.convs[0].num_relations
        # new_rel_conv_num = self.kg.snapshots[self.args.snapshot].num_relations + num_clusters * 2
        new_rel_conv_num = self.kg.reduced_snapshots[self.args.snapshot].num_relations
        
        ori_rel_emb_num = self.kg.snapshots[self.args.snapshot].num_relations
        new_rel_emb_num = self.kg.reduced_snapshots[self.args.snapshot].num_relations
        # if self.args.inverse:
        #     new_rel_emb_num = self.kg.num_relations + num_clusters * 2
        # else:
        #     new_rel_emb_num = self.kg.num_relations + num_clusters

        self.kg.num_entities = new_ent_emb_num
        self.kg.num_relations = new_rel_emb_num

        # new vessel 
        new_ent_embeddings, new_rel_embeddings, new_conv_weights = self.expand_param_size(new_ent_emb_num, new_rel_emb_num, new_rel_conv_num)

        new_ent_embeddings[:ori_ent_emb_num] = torch.nn.Parameter(self.entity_embedding.weight.data).to(self.args.gpu)
        new_ent_embeddings[ori_ent_emb_num:] = torch.nn.Parameter(cluster_embeddings).to(self.args.gpu)
        new_rel_embeddings[:ori_rel_emb_num] = torch.nn.Parameter(self.relation_embedding.data).to(self.args.gpu)

        self.entity_embedding.weight = torch.nn.Parameter(new_ent_embeddings).to(self.args.gpu)
        self.relation_embedding = torch.nn.Parameter(new_rel_embeddings).to(self.args.gpu)

        # RGCNConvLayer 수정 
        for i, conv in enumerate(self.convs):
            new_conv_weights[i][:ori_rel_conv_num, :, :, :] = conv.weight.data
            conv.weight = torch.nn.Parameter(new_conv_weights[i])
            conv.num_relations = new_rel_conv_num

    def get_cluster_embedding_simple(self, cluster2node):
        # importance = self.kg.snapshots[self.args.snapshot].importance

        cluster_embeddings = dict()

        for node, neighbors in cluster2node.items():
            neighbor_emb = self.entity_embedding.weight.data[neighbors]
            cluster_emb = torch.mean(neighbor_emb).to(self.args.gpu)

            cluster_embeddings[node] = cluster_emb

        return cluster_embeddings

    def get_cluster_embedding_true(self, cluster2node):
        cluster_embeddings = dict()
        cluster_weights = [dict() for _ in range(self.args.num_layers)]
        edge_index = self.kg.snapshots[self.args.snapshot].edge_index
        edge_type = self.kg.snapshots[self.args.snapshot].edge_type

        src, dst = edge_index

        block_emb_dim = int(self.args.emb_dim / self.args.block_dim)
        block_hid_dim = int(self.args.hid_dim / self.args.block_dim)

        hiddens = [self.entity_embedding.weight]
        x = self.entity_embedding.weight
        for i, conv in enumerate(self.convs):
            if i < self.args.num_layers - 1:
                x = conv(edge_index=edge_index, edge_type=edge_type, x=x)
                hiddens.append(x)

        for node, neighbors in cluster2node.items():
            cluster_embedding = torch.zeros(self.args.emb_dim).to(self.args.gpu)
            dividends = [torch.zeros(self.args.emb_dim).to(self.args.gpu) for _ in range(self.args.num_layers)]
            c_weights = [torch.zeros(self.args.emb_dim).to(self.args.gpu) for _ in range(self.args.num_layers)]
            
            idx = dst == node
            assert torch.equal(neighbors, src[idx])

            edge_types = edge_type[idx]
            edge_type_unique, counts = torch.unique(edge_types, return_counts=True)

            for neighbor, et in zip(neighbors, edge_types):
                neigh_embedding_0 = self.entity_embedding.weight[neighbor]
                cluster_embedding += (1 / counts[edge_type_unique == et]) * neigh_embedding_0

                for i in range(self.args.num_layers):
                    neigh_emb = hiddens[i][neighbor]
                    conv_weight = self.convs[i].weight[et]
                    
                    dividends[i] += (1 / counts[edge_type_unique == et]) * neigh_emb
                    in_dim = block_emb_dim if i == 0 else block_hid_dim
                    c_weights[i] += (1 / counts[edge_type_unique == et]) * torch.bmm(neigh_emb.view(self.args.block_dim, in_dim).unsqueeze(1), conv_weight).view(-1)
            
            cluster_embeddings[node] = cluster_embedding
            
            for i in range(self.args.num_layers):
                c_weights[i] = c_weights[i] / dividends[i]
                
                in_dim = block_emb_dim if i == 0 else block_hid_dim
                out_dim = block_emb_dim if i == self.args.num_layers - 1 else block_hid_dim
                
                cluster_weights[i][node] = torch.zeros(self.args.block_dim, in_dim, out_dim).to(self.args.gpu)
                for b in range(self.args.block_dim):
                    cluster_weights[i][node][b] = torch.diag(c_weights[i][in_dim * b : in_dim * (b + 1)])

        return cluster_embeddings, cluster_weights

    def get_cluster_embedding(self, edge_index, cluster2node): # N : entity 개수 + cluster 개수 
        '''
        Parameters
        ------------------
        edge_index : list
            edge_index of the reduced graph
        embeddings : tensor
            embeddings of nodes of the combined graph 
        cluster2node : list
            contains the member nodes of each cluster, (# of clusters, # of members per cluster)
        N : int 
            the number of nodes(entity + cluster) of the reduced graph 

        Returns
        ------------------
        cluster_embeddings : tensor
        '''
        num_clusters = len(cluster2node)
        cluster_embeddings = torch.zeros(num_clusters, self.args.emb_dim) # cluster embedding을 학습 가능하게 할지는 고민해봐야 될 듯 

        contributions = get_contributions(edge_index, cluster2node, self.kg.num_entities)

        for i in tqdm(range(num_clusters), desc="Cluster embedding calc"):
            members = cluster2node[i]
            contribution = contributions[i].to(self.args.gpu)

            member_emb = self.entity_embedding.weight.data[members] # (num_members, emb_dim)
            cluster_emb = torch.sum(contribution * member_emb, dim=0) # (emb_dim) 
            cluster_embeddings[i, :] = cluster_emb

        return cluster_embeddings
    
    def get_reduced_info_simple(self):

        pass

    def get_reduced_info(self, edge_index, edge_type, cluster2node, node2cluster):
        def convert_idx(ori, n2c_val, N):
            if n2c_val == -1: # cluster가 아니라 단 하나의 node일 때 
                return ori
            return n2c_val + N # cluster일 때 

        neighbors = dict()
        cluster_rel = dict()

        given_num_entities = self.kg.combined_snapshots[self.args.snapshot].num_entities # num_nodes from given graph(graph before reduction) 
        rel_id = self.kg.combined_snapshots[self.args.snapshot].num_relations # num_relations from given graph(graph before reduction)
        
        edge_h, edge_t = [], []
        edge_r = []
        
        for i in tqdm(range(edge_index.shape[1]), desc="Reduce info"):
            source, dest = edge_index[0, i], edge_index[1, i]
            source_c = convert_idx(source, node2cluster[source], given_num_entities)
            if source_c not in cluster_rel.keys():
                cluster_rel[source_c] = rel_id
                rel_id += 2
            dest_c = convert_idx(dest, node2cluster[dest], given_num_entities)
            if dest_c not in cluster_rel.keys():
                cluster_rel[dest_c] = rel_id
                rel_id += 2
                
            if source_c == dest_c or dest_c in neighbors.get(source_c, set()) or (source != source_c and dest != dest_c):
                continue
            # neighbors[source_c] = neighbors.get(source_c, set()).add(dest_c)        
            neighbors.setdefault(source_c, set()).add(dest_c)
            edge_h.append(source_c)
            edge_t.append(dest_c)
            
            if source == source_c and dest == dest_c: # 둘 다 entity 그대로면 원래 있던 edge_type 그대로 사용 
                # edge_r.append(find_edge_type(edge_index, edge_type, source, dest))
                edge_r.append(self.kg.snapshots[self.args.snapshot].match_edge_type[(int(source), int(dest))])
            else:
                if source_c in cluster_rel.keys():
                    edge_r.append(cluster_rel[source_c])
                else:
                    edge_r.append(cluster_rel[dest_c])
                
        reduced_num_entities = given_num_entities + len(cluster2node)
        reduced_num_relations = rel_id
        reduced_edge_index = build_edge_index(edge_h, edge_t).to(self.args.gpu)
        reduced_edge_type = torch.cat(
            [torch.LongTensor(edge_r), torch.LongTensor(edge_r) + 1]).to(self.args.gpu)
        
        return reduced_num_entities, reduced_num_relations, reduced_edge_index, reduced_edge_type
    
    def switch_snapshot(self):
        self.store_old_parameters()

        new_num_entities_emb = self.kg.snapshots[self.args.snapshot + 1].num_entities + self.args.cluster_num
        if self.args.only_provide:
            new_num_relations_emb = self.kg.snapshots[self.args.snapshot + 1].num_relations + self.args.cluster_num
            new_num_relations_conv = self.kg.snapshots[self.args.snapshot + 1].num_relations + self.args.cluster_num
        else:
            new_num_relations_emb = self.kg.snapshots[self.args.snapshot + 1].num_relations + self.args.cluster_num * 2
            new_num_relations_conv = self.kg.snapshots[self.args.snapshot + 1].num_relations + self.args.cluster_num * 2

        num_entities_emb = self.kg.snapshots[self.args.snapshot].num_entities
        num_relations_emb = self.kg.snapshots[self.args.snapshot].num_relations
        num_relations_conv = self.kg.snapshots[self.args.snapshot].num_relations

        new_ent_embeddings, new_rel_embeddings, new_conv_weights = self.expand_param_size(new_num_entities_emb, new_num_relations_emb, new_num_relations_conv)

        # Embedding 수정 
        ent_embeddings = self.entity_embedding.weight[:num_entities_emb, :]
        rel_embeddings = self.relation_embedding[:num_relations_emb, :]
        new_ent_embeddings[:num_entities_emb] = torch.nn.Parameter(ent_embeddings.data).to(self.args.gpu)
        new_rel_embeddings[:num_relations_emb] = torch.nn.Parameter(rel_embeddings.data).to(self.args.gpu)

        self.entity_embedding.weight = torch.nn.Parameter(new_ent_embeddings).to(self.args.gpu)
        self.relation_embedding = torch.nn.Parameter(new_rel_embeddings).to(self.args.gpu)

        # RGCNConvLayer 수정 
        for i, conv in enumerate(self.convs):
            conv_weight = conv.weight[:num_relations_conv]
            new_conv_weights[i][:num_relations_conv, :, :, :] = conv_weight.data
            conv.weight = torch.nn.Parameter(new_conv_weights[i])
            conv.num_relations = new_num_relations_conv

        if self.args.simple:
            self.add_clusters_simple()
        else:
            self.add_clusters_true()


    def loss(self, x, head, rel, tail, label):
        x = x[:self.kg.snapshots[self.args.snapshot].num_entities, :]
        rel_emb = self.relation_embedding[:self.kg.snapshots[self.args.snapshot].num_relations, :]

        loss = self.decoder.loss(x, rel_emb, head, rel, tail, label) + args.penalty * self.reg_loss(x)
    
        return loss
    
    def predict(self, x, head, rel):
        x = x[:self.kg.snapshots[self.args.snapshot_test].num_entities, :]
        rel_emb = self.relation_embedding[:self.kg.snapshots[self.args.snapshot_test].num_relations, :]

        return self.decoder.predict(x, rel_emb, head, rel, self.kg)