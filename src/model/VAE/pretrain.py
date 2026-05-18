import torch
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from tqdm import tqdm, trange
import gc

from ...parse_args import args
from .cvae import VAE

def pretrain(x_ori, edge_index):
    num_nodes = x_ori.size(0)
    src, dst = edge_index

    pairs = []   # store (center_node, neighbor_node)
    for node in range(num_nodes):
        neighbors = torch.unique(torch.cat([src[dst==node], dst[src==node]]))
        for nbr in neighbors:
            pairs.append((node, nbr))

    pairs = torch.tensor(pairs) # shape (N_pairs, 2)
    dataset = TensorDataset(pairs)
    dataloader = DataLoader(dataset, batch_size=args.pretrain_batch_size, shuffle=True)
    
    cvae = VAE(
                encoder_layer_sizes=[x_ori.shape[1], 256],
                latent_size=args.latent_size,
                decoder_layer_sizes=[256, x_ori.shape[1]],
                conditional=args.conditional,
                conditional_size=x_ori.shape[1]
    ).to(args.gpu)
    cvae_optimizer = optim.Adam(cvae.parameters(), lr=args.pretrain_lr)

    t = 0
    cvae.train()
    for _ in trange(100, desc='Pretraining CVAE'):
        for _, (pair_batch, ) in enumerate(tqdm(dataloader)):
            # print(pair_batch.shape)

            cvae_optimizer.zero_grad()
            
            t += 1

            nodes = pair_batch[:, 0]
            neighs = pair_batch[:, 1]
            x = x_ori[neighs]
            c = x_ori[nodes]

            if args.conditional:
                recon_x, means, log_vars, _ = cvae(x, c)
            else:
                recon_x, means, log_vars, _ = cvae(x)
            cvae_loss = cvae.loss(recon_x, x, means, log_vars)
            cvae_loss.backward()
            cvae_optimizer.step()

            if t >= args.total_iterations:
                return cvae