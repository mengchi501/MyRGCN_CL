import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm, trange


from src.model.GCN.RGCN import *
from src.model.VAE.vae import VAE

class LARGCN(RGCN):
    def __init__(self, args, kg, ss_id=0):
        super(LARGCN, self).__init__(args, kg, ss_id)

        num_relations_conv = self.kg.snapshots[ss_id].num_relations

        if not self.args.inverse:
            num_relations_conv *= 2

        self.init_layers(args.emb_dim, args.hid_dim, num_relations_conv)

        self.init_decoder()

        self.vae = VAE(
                        encoder_layer_sizes=[self.args.emb_dim, 256],
                        latent_size=args.latent_size,
                        decoder_layer_sizes=[256, self.args.emb_dim],
                        conditional=args.conditional,
                        conditional_size=self.args.emb_dim
                    ).to(self.args.gpu)
        self.cvae_optimizer = optim.Adam(self.vae.parameters(), lr=args.pretrain_lr)

    def init_layers(self, emb_dim, hid_dim, num_relations_conv):
        self.convs = nn.ModuleList()
        for i in range(self.args.num_layers):
            in_dim = (emb_dim * 2) if i == 0 else hid_dim
            out_dim = emb_dim if i == self.args.num_layers - 1 else hid_dim
            
            if args.gcn.lower() == 'fastrgcn':
                self.convs.append(FastRGCNConv(in_channels=in_dim, 
                                    out_channels=out_dim, 
                                    num_relations=num_relations_conv,
                                    num_blocks=args.block_dim))
            elif args.gcn.lower() == 'rgcn':
                self.convs.append(RGCNConv(in_channels=in_dim, 
                                    out_channels=out_dim, 
                                    num_relations=num_relations_conv,
                                    num_blocks=args.block_dim))
            elif args.gcn.lower() == 'gcn':
                self.convs.append(GCNConv(in_channels=in_dim, 
                                    out_channels=out_dim, 
                                    add_self_loops=True
                                    ))
        
        if args.activ_func == 'relu':
            self.activ_func = F.relu
        else:
            self.activ_func = F.relu

    def forward(self, augmented_embeddings, edge_index, edge_type):
        x = self.entity_embedding.weight
        x = torch.cat([x, augmented_embeddings], dim=1)

        for i, conv in enumerate(self.convs):
            if self.args.gcn != 'gcn':
                x = conv(edge_index=edge_index, edge_type=edge_type, x=x)
            else:
                x = conv(edge_index=edge_index, x=x)
            
            if i < self.args.num_layers - 1:
                x = self.activ_func(x)
                x = F.dropout(x, p=self.args.dropout_general, training=self.training)
        
        return x

    def train_vae(self):
        num_nodes = self.kg.snapshots[self.args.snapshot].num_entities
        src, dst = self.kg.snapshots[self.args.snapshot].edge_index

        pairs = []   # store (center_node, neighbor_node)
        for node in range(num_nodes):
            neighbors = torch.unique(torch.cat([src[dst==node], dst[src==node]]))
            for nbr in neighbors:
                pairs.append((node, nbr))

        pairs = torch.tensor(pairs) # shape (N_pairs, 2)
        dataset = TensorDataset(pairs)
        dataloader = DataLoader(dataset, batch_size=self.args.pretrain_batch_size, shuffle=True)

        '''Training Process'''
        self.args.logger.info("Training VAE...")
        t = 0
        self.vae.train()
        done = False
        for _ in range(100):
            for _, (pair_batch, ) in enumerate(dataloader):
                # print(pair_batch.shape)

                self.cvae_optimizer.zero_grad()
                
                t += 1

                nodes = pair_batch[:, 0]
                neighs = pair_batch[:, 1]
                x = self.entity_embedding.weight[neighs]
                c = self.entity_embedding.weight[nodes]

                if self.args.conditional:
                    recon_x, means, log_vars, _ = self.vae(x, c)
                else:
                    recon_x, means, log_vars, _ = self.vae(x)
                cvae_loss = self.vae.loss(recon_x, x, means, log_vars)
                cvae_loss.backward()
                self.cvae_optimizer.step()

                if t >= self.args.total_iterations:
                    done = True
                    break
            if done:
                break
        self.args.logger.info("Training VAE Done")
        # self.vae.freeze_vae()
    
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
        relation_embedding = nn.Parameter(torch.Tensor(new_rel_emb_num, self.args.emb_dim)).to(self.args.gpu)
        nn.init.xavier_uniform_(relation_embedding, gain=nn.init.calculate_gain('relu'))

        conv_weights = []
        for i in range(self.args.num_layers):
            in_dim = (block_emb_dim * 2) if i == 0 else block_hid_dim
            out_dim = block_emb_dim if i == self.args.num_layers - 1 else block_hid_dim
            
            conv_weight = torch.nn.Parameter(torch.Tensor(new_rel_conv_num, self.args.block_dim, in_dim, out_dim)).to(self.args.gpu)
            glorot(conv_weight)
            conv_weights.append(conv_weight.data)
        
        return entity_embedding.weight.data, relation_embedding.data, conv_weights