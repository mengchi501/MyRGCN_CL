import torch

from ...parse_args import args

def get_augmented_embeddings(cvae_model, embeddings, num_entities):
    z = torch.randn([num_entities, cvae_model.latent_size]).to(args.gpu)
    augmented_embeddings = cvae_model.inference(z, embeddings)
    return augmented_embeddings