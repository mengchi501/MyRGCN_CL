import torch
from torch import Tensor
from torch.nn import Parameter
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.utils import scatter
from typing import Optional, Tuple, Union

class MyRGCNConv(MessagePassing):
    r"""Continual Learning RGCN Convolution using Degree-Weighted CMA
    
    This layer tracks historical aggregated messages (\mu) and cumulative degrees (c)
    as non-trainable buffers. To avoid massive OOM errors on large sparse graphs,
    it maps operations exclusively via sparse key-value tracking instead of dense 3D tensors.
    """
    def __init__(
        self,
        in_channels: Union[int, Tuple[int, int]],
        out_channels: int,
        num_relations: int,
        num_blocks: Optional[int] = None,
        aggr: str = 'mean',
        root_weight: bool = True,
        bias: bool = True,
        **kwargs,
    ):
        super().__init__(aggr=aggr, node_dim=0, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_relations = num_relations
        self.num_blocks = num_blocks

        if isinstance(in_channels, int):
            in_channels = (in_channels, in_channels)
        self.in_channels_l = in_channels[0]

        if num_blocks is not None:
            assert (in_channels[0] % num_blocks == 0
                    and out_channels % num_blocks == 0)
            self.weight = Parameter(
                torch.empty(num_relations, num_blocks,
                            in_channels[0] // num_blocks,
                            out_channels // num_blocks))
        else:
            self.weight = Parameter(
                torch.empty(num_relations, in_channels[0], out_channels))

        if root_weight:
            self.root = Parameter(torch.empty(in_channels[1], out_channels))
        else:
            self.register_parameter('root', None)

        if bias:
            self.bias = Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)

        # Buffers for Continual Learning (CMA) - Memory Optimized
        self.register_buffer('c', torch.empty(0))
        self.register_buffer('d', torch.empty(0))
        self.register_buffer('mu_keys', torch.empty(0, dtype=torch.long))
        self.register_buffer('mu_values', torch.empty(0, self.out_channels))
        self.register_buffer('H', torch.empty(0, self.out_channels))

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        glorot(self.weight)
        if getattr(self, 'root', None) is not None:
            glorot(self.root)
        if getattr(self, 'bias', None) is not None:
            zeros(self.bias)

    def expand_memory(self, num_nodes: int, num_relations: int):
        """Pads the history buffers to accommodate newly added entities and relations."""
        device = self.weight.device
        
        if getattr(self, 'c', None) is None or self.c.numel() == 0:
            self.register_buffer('c', torch.zeros((num_nodes, num_relations), device=device))
            self.register_buffer('d', torch.zeros((num_nodes, num_relations), device=device))
            self.register_buffer('mu_keys', torch.empty(0, dtype=torch.long, device=device))
            self.register_buffer('mu_values', torch.empty((0, self.out_channels), device=device))
            self.register_buffer('H', torch.zeros((num_nodes, self.out_channels), device=device))
            return

        curr_nodes, curr_rels = self.c.shape
        if num_nodes > curr_nodes or num_relations > curr_rels:
            new_nodes = max(num_nodes, curr_nodes)
            new_rels = max(num_relations, curr_rels)
            
            new_c = torch.zeros((new_nodes, new_rels), device=device)
            new_c[:curr_nodes, :curr_rels] = self.c
            self.register_buffer('c', new_c)
            
            new_d = torch.zeros((new_nodes, new_rels), device=device)
            if getattr(self, 'd', None) is not None and self.d.numel() > 0:
                d_nodes, d_rels = self.d.shape
                new_d[:d_nodes, :d_rels] = self.d
            self.register_buffer('d', new_d)
            
            new_H = torch.zeros((new_nodes, self.out_channels), device=device)
            if getattr(self, 'H', None) is not None and self.H.size(0) > 0:
                H_nodes = self.H.size(0)
                new_H[:H_nodes] = self.H
            self.register_buffer('H', new_H)
            
            if num_relations > curr_rels and self.mu_keys.numel() > 0:
                old_nodes = self.mu_keys // curr_rels
                old_rels = self.mu_keys % curr_rels
                new_keys = old_nodes * new_rels + old_rels
                self.register_buffer('mu_keys', new_keys)

    def prepare_snapshot(self, edge_index: Tensor, edge_type: Tensor, num_nodes: int, num_relations: int):
        """Pre-calculates current degree d and historical momentum H for the snapshot."""
        self.expand_memory(num_nodes, num_relations)
        
        device = edge_index.device
        target = edge_index[1]
        
        combined_index = target * num_relations + edge_type
        
        # Compute exact d for current snapshot
        ones = torch.ones_like(target, dtype=torch.float)
        combined_d = scatter(ones, combined_index, dim=0, dim_size=num_nodes * num_relations)
        new_d = combined_d.view(num_nodes, num_relations)
        self.register_buffer('d', new_d)
        
        # Pre-compute historical momentum H for active nodes
        H = torch.zeros((num_nodes, self.out_channels), device=device)
        if self.mu_keys.numel() > 0:
            d_flat = new_d.view(-1)
            c_flat = self.c.view(-1)
            
            d_k = d_flat[self.mu_keys]
            c_k = c_flat[self.mu_keys]
            
            alpha_k = torch.where(c_k + d_k > 0, d_k / (c_k + d_k), torch.zeros_like(d_k))
            
            H_values = (1 - alpha_k).unsqueeze(-1) * self.mu_values
            
            nodes = self.mu_keys // num_relations
            H = scatter(H_values, nodes, dim=0, dim_size=num_nodes)
            
        self.register_buffer('H', H)

    def forward(self, x: Union[Tensor, Tuple[Tensor, Tensor]], edge_index: Tensor, edge_type: Tensor):
        x_l = x[0] if isinstance(x, tuple) else x
        x_r = x[1] if isinstance(x, tuple) else x
        
        size = (x_l.size(0), x_r.size(0))
        num_nodes = size[1]
        
        self.expand_memory(num_nodes, self.num_relations)
        
        out = self.propagate(edge_index, x=x_l, edge_type=edge_type, size=size)
        
        root = self.root
        if root is not None:
            if not torch.is_floating_point(x_r):
                out = out + root[x_r]
            else:
                out = out + x_r @ root
                
        if self.bias is not None:
            out = out + self.bias
            
        return out

    def message(self, x_j: Tensor, edge_type: Tensor) -> Tensor:
        weight = self.weight
        if self.num_blocks is not None:
            w = weight[edge_type].view(-1, weight.size(2), weight.size(3))
            x_j_view = x_j.view(-1, 1, weight.size(2))
            return torch.bmm(x_j_view, w).view(-1, self.out_channels)
        else:
            return torch.bmm(x_j.unsqueeze(-2), weight[edge_type]).squeeze(-2)

    def aggregate(self, inputs: Tensor, edge_type: Tensor, index: Tensor, dim_size: Optional[int] = None) -> Tensor:
        num_nodes = dim_size if dim_size is not None else int(index.max()) + 1
        num_relations = self.num_relations
        
        if getattr(self, 'H', None) is None or self.H.numel() == 0 or self.H.size(0) < num_nodes:
            self.expand_memory(num_nodes, num_relations)
            
        if getattr(self, 'd', None) is None or self.d.numel() == 0 or self.d.size(0) < num_nodes:
            d = torch.zeros((num_nodes, num_relations), device=inputs.device)
            combined_index = index * num_relations + edge_type
            ones = torch.ones_like(index, dtype=torch.float)
            d_flat = scatter(ones, combined_index, dim=0, dim_size=num_nodes * num_relations)
            d[:num_nodes, :num_relations] = d_flat.view(num_nodes, num_relations)[:num_nodes, :num_relations]
        else:
            d = self.d[:num_nodes, :num_relations]
            
        c_old = self.c[:num_nodes, :num_relations]
        c_new = c_old + d
        
        # CMA mathematically simplifies to scattering (inputs / c_new) directly to target nodes
        combined_index = index * num_relations + edge_type
        c_new_edge = c_new.view(-1)[combined_index]
        
        norm_inputs = torch.where(c_new_edge.unsqueeze(-1) > 0, inputs / c_new_edge.unsqueeze(-1), torch.zeros_like(inputs))
        
        current_m = scatter(norm_inputs, index, dim=0, dim_size=num_nodes)
        
        # Combine with precalculated historical momentum H
        out = self.H[:num_nodes] + current_m
        return out

    @torch.no_grad()
    def update_history(self, x: Union[Tensor, Tuple[Tensor, Tensor]], edge_index: Tensor, edge_type: Tensor):
        """Computes and locks the final \mu for the snapshot, and updates c."""
        x_l = x[0] if isinstance(x, tuple) else x
        x_r = x[1] if isinstance(x, tuple) else x
        
        size = (x_l.size(0), x_r.size(0))
        num_nodes = size[1]
        num_relations = self.num_relations
        
        self.expand_memory(num_nodes, num_relations)
        
        row, col = edge_index
        x_j = x_l[row]
        
        weight = self.weight
        if self.num_blocks is not None:
            w = weight[edge_type].view(-1, weight.size(2), weight.size(3))
            x_j_view = x_j.view(-1, 1, weight.size(2))
            m_j = torch.bmm(x_j_view, w).view(-1, self.out_channels)
        else:
            m_j = torch.bmm(x_j.unsqueeze(-2), weight[edge_type]).squeeze(-2)
            
        combined_index = col * num_relations + edge_type
        
        new_keys, inverse_indices = torch.unique(combined_index, return_inverse=True)
        
        ones = torch.ones_like(col, dtype=torch.float)
        d_sparse = scatter(ones, inverse_indices, dim=0, dim_size=len(new_keys))
        
        if self.mu_keys.numel() > 0:
            all_keys = torch.cat([self.mu_keys, new_keys])
            unique_keys = torch.unique(all_keys)
        else:
            unique_keys = new_keys
            
        k_mu_old = torch.zeros((len(unique_keys), self.out_channels), device=self.weight.device)
        if self.mu_keys.numel() > 0:
            idx_old_in_unique = torch.searchsorted(unique_keys, self.mu_keys)
            k_mu_old[idx_old_in_unique] = self.mu_values
            
        c_old_k = self.c.view(-1)[unique_keys].unsqueeze(-1)
        
        idx_new_in_unique = torch.searchsorted(unique_keys, new_keys)
        d_k = torch.zeros(len(unique_keys), device=self.weight.device)
        d_k[idx_new_in_unique] = d_sparse
        d_k = d_k.unsqueeze(-1)
        
        c_new_k = c_old_k + d_k
        
        idx_combined_in_unique = torch.searchsorted(unique_keys, combined_index)
        k_m_sum = scatter(m_j, idx_combined_in_unique, dim=0, dim_size=len(unique_keys))
        
        alpha_m = torch.where(c_new_k > 0, k_m_sum / c_new_k, torch.zeros_like(k_m_sum))
        alpha = torch.where(c_new_k > 0, d_k / c_new_k, torch.zeros_like(d_k))
        
        mu_values = (1 - alpha) * k_mu_old + alpha_m
        mu_keys = unique_keys
        
        self.register_buffer('mu_keys', mu_keys)
        self.register_buffer('mu_values', mu_values)
        
        new_d_dense = torch.zeros((num_nodes * num_relations), device=self.weight.device)
        new_d_dense[new_keys] = d_sparse
        self.register_buffer('d', new_d_dense.view(num_nodes, num_relations))
        self.c = self.c + self.d
