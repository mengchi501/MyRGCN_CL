import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from ..BaseModel import BaseModel

class Encoder(nn.Module):
    def __init__(self, layer_sizes, latent_size, conditional, conditional_size):
        super(Encoder, self).__init__()

        print(layer_sizes)

        self.conditional = conditional
        if self.conditional:
            layer_sizes[0] += conditional_size
        
        self.MLP = nn.Sequential()

        for i, (in_size, out_size) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
            self.MLP.add_module(name="L{:d}".format(i), module=nn.Linear(in_size, out_size))
            self.MLP.add_module(name="B{:d}".format(i), module=nn.BatchNorm1d(out_size))
            self.MLP.add_module(name="A{:d}".format(i), module=nn.ReLU())

        self.linear_means = nn.Linear(layer_sizes[-1], latent_size)
        self.linear_log_var = nn.Linear(layer_sizes[-1], latent_size)

    def forward(self, x, c=None):
        '''
        Returns the latent representation (means & log_vars)
        '''
        if self.conditional:
            '''concatenate the raw feature and the conditional input'''
            x = torch.cat((x, c), dim=-1)
        
        x = self.MLP(x)

        means = self.linear_means(x)
        log_vars = self.linear_log_var(x)

        return means, log_vars

class Decoder(nn.Module):
    def __init__(self, layer_sizes, latent_size, conditional, conditional_size):
        super(Decoder, self).__init__()

        self.conditional = conditional
        if self.conditional:
            input_size = latent_size + conditional_size
        else:
            input_size = latent_size

        self.MLP = nn.Sequential()

        for i, (in_size, out_size) in enumerate(zip([input_size] + layer_sizes[:-1], layer_sizes)):
            self.MLP.add_module(name="L{:d}".format(i), module=nn.Linear(in_size, out_size))
            self.MLP.add_module(name="B{:d}".format(i), module=nn.BatchNorm1d(out_size))
            if i + 1 < len(layer_sizes):
                self.MLP.add_module(name="A{:d}".format(i), module=nn.ReLU())
            else:
                self.MLP.add_module(name="tanh", module=nn.Tanh())
    
    def forward(self, z, c):
        '''
        Returns the reconstructed feature (i.e. x)
        '''
        if self.conditional:
            z = torch.cat((z, c), dim=-1)
        
        x = self.MLP(z)

        return x


class VAE(nn.Module):
    def __init__(self, encoder_layer_sizes, latent_size, decoder_layer_sizes, conditional=False, conditional_size=0):
        '''
        Parameters
        ---------------
        encoder_layer_sizes : list
            each element represents the size of each layer of the MLP of the encoder
        latent_size : int
            the size of the latent representation 
        decoder_layer_sizes : list
            each element represents the size of each layer of the MLP of the decoder
        conditional : bool
            whether there is a condition
        conditional_size : int
            the size of the conditional input 
        '''
        super(VAE, self).__init__()

        if conditional:
            assert conditional_size > 0

        self.latent_size = latent_size
        self.encoder = Encoder(
            layer_sizes=encoder_layer_sizes,
            latent_size=latent_size,
            conditional=conditional,
            conditional_size=conditional_size
        )
        self.decoder = Decoder(
            layer_sizes=decoder_layer_sizes,
            latent_size=latent_size,
            conditional=conditional,
            conditional_size=conditional_size
        )
    
    def forward(self, x, c=None):
        means, log_vars = self.encoder(x, c)
        z = self.reparameterize(means, log_vars)
        recon_x = self.decoder(z, c)

        return recon_x, means, log_vars, z
        
    def reparameterize(self, means, log_vars):
        std = torch.exp(0.5 * log_vars)
        eps = torch.randn_like(std) # normal distribution에 따라 생성되는 값 

        return means + eps * std
    
    def inference(self, z, c=None):
        recon_x = self.decoder(z, c)
        
        return recon_x
    
    def loss(self, recon_x, x, means, log_vars):
        BCE = F.mse_loss(recon_x, x, reduction='sum')
        KLD = -0.5 * torch.sum(1 + log_vars - means.pow(2) - log_vars.exp())
        return (BCE + KLD) / x.size(0)

    def store_old_parameters(self):
        '''
        Store the learned model after training on a snapshot
        '''
        for name, param in self.named_parameters():
            name = name.replace('.', '_')
            if param.requires_grad:
                value = param.data
                self.register_buffer('old_data_{}_{}'.format(self.args.snapshot, name), value.clone().detach())