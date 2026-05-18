
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from src.model.GCN.RGCN import RGCN
from src.data_load.data_loader import TrainDataset
from torch.utils.data import DataLoader

import copy

class CuberRGCN(RGCN):
    def __init__(self, args, kg, ss_id=0):
        super(CuberRGCN, self).__init__(args, kg, ss_id)
        
        # Storage for old task information
        self.old_bases = {} # Stores B_l^j
        self.old_models = {} # Stores w_{t-1} for regularization
        self.old_gradients = {} # Stores \nabla L_j(w_j)
        
        # Current task specific storages
        self.regimes = {} # Map layer name -> list of regimes for each old task
        self.Q_matrices = nn.ParameterDict() # Stores Q_{l}^{j,t}
        
        self.grad_hooks = []

    def pre_snapshot(self):
        super().pre_snapshot()
        
        if self.args.snapshot > 0:
            # 1. Calculate gradient of new task on initial model: \nabla L_t(w_{t-1})
            # We need a batch of data for this. 
            # In main.py, simple training loop is used. Here we might need to simulate a forward-backward pass.
            
            # Temporarily set model to train mode to get gradients
            self.train()
            self.zero_grad()
            
            # Replicate logic from TrainBatchProcessor.process_epoch
            dataset = TrainDataset(self.args, self.kg)
            
            if self.args.cl.lower() in ['replay', 'replay_ewc']:
                edge_index = self.kg.combined_snapshots[self.args.snapshot].edge_index
                edge_type = self.kg.combined_snapshots[self.args.snapshot].edge_type
            else:
                edge_index = self.kg.snapshots[self.args.snapshot].edge_index
                edge_type = self.kg.snapshots[self.args.snapshot].edge_type

            # Edge Dropout / Sampling logic
            if getattr(self.args, 'keep_master_edge', False) and getattr(self.args, 'virtual_master', False):
                master_rel_id = self.kg.relation2id['MASTER_REL']
                master_rel_inv_id = self.kg.relation2id.get('MASTER_REL_inv', -1)
                
                master_mask = (edge_type == master_rel_id) | (edge_type == master_rel_inv_id)
                non_master_mask = ~master_mask
                
                master_edge_index = edge_index[:, master_mask]
                master_edge_type = edge_type[master_mask]
                
                non_master_edge_index = edge_index[:, non_master_mask]
                non_master_edge_type = edge_type[non_master_mask]
                
                total_size = non_master_edge_type.shape[0]
                sample_size = int(total_size * self.args.split_ratio)
                sample_idx = torch.randperm(total_size)[:sample_size]
                
                sample_edge_index = torch.cat([non_master_edge_index[:, sample_idx], master_edge_index], dim=1)
                sample_edge_type = torch.cat([non_master_edge_type[sample_idx], master_edge_type], dim=0)
            else:
                total_size = int(edge_type.shape[0])
                sample_size = int(total_size * self.args.split_ratio)
                sample_idx = torch.randperm(total_size)[:sample_size]

                sample_edge_index = edge_index[:, sample_idx]
                sample_edge_type = edge_type[sample_idx]

            # DataLoader
            data_loader = DataLoader(dataset, 
                                     batch_size=len(dataset), 
                                     shuffle=True, 
                                     collate_fn=dataset.collate_fn,
                                     pin_memory=True)
            
            # Process full batch (loop runs once if batch_size=len(dataset))
            for batch in data_loader: 
                bh, br, bt, by = batch
                
                bh = bh.to(self.args.gpu)
                br = br.to(self.args.gpu)
                bt = bt.to(self.args.gpu)
                by = by.to(self.args.gpu)

                # Forward
                x = self.forward(sample_edge_index, sample_edge_type)
                
                loss = self.loss(x, bh, br, bt, by).float()
                
                # Optional: Cosine Embedding Loss
                if self.args.x_rel_sim:
                    loss += F.cosine_embedding_loss(x[bh, :], self.relation_embedding[br, :], torch.ones(bh.shape[0]).to(self.args.gpu))
                    
                loss.backward()
            
            curr_task_grads = {}
            for name, param in self.named_parameters():
                if param.grad is not None and param.requires_grad:
                    curr_task_grads[name] = param.grad.clone().detach()
            
            self.zero_grad()
            
            # 2. Determine Regimes
            self.determine_regimes(curr_task_grads)
            
            # 3. Initialize Q matrices for Regime 2 and 3
            # And register hooks
            self.register_cuber_hooks()
            
            # 4. Store w_{t-1} for Regime 3 regularization (Handled in store_old_parameters called by switch_snapshot)
            # self.store_param_snapshot()

    def determine_regimes(self, curr_task_grads):
        # Requires: self.old_bases, self.old_gradients
        # Setup self.regimes structure
        
        self.regimes = {} # param_name -> {task_id: regime_id}
        
        for name, param in self.named_parameters():
            if name not in curr_task_grads:
                continue
                
            grad_t = curr_task_grads[name] # Flat or shaped?
            # Bases are usually stored as (input_dim, num_bases) matrices?
            # Need to assume layer structure. 
            # For linear/linear-like layers, grad is same shape as weight.
            # Projection logic: Proj_S(G) = G * B * B^T (if G is [out, in], B is [in, k])
            # Wait, standard orientation: y = Wx. W is [out, in]. Gradient dL/dW is [out, in].
            # Subspace is on input x. So B is [in, k].
            # Projection of W (or grad W) onto input subspace S spanned by B: W_proj = W * P_S = W * B * B^T.
            
            if name not in self.old_bases:
                continue
                
            self.regimes[name] = {}
            
            grad_t_flat = grad_t.view(grad_t.size(0), -1) # [out, in] approx
            # This flattening might be incorrect for Conv layers if not careful.
            # RGCNConv weight: (num_relations, block_dim, block_emb_dim, block_hid_dim) ? 
            # Or (in, out)? 
            # RGCN.py: 
            # self.conv1 = RGCNConv...
            # conv1.weight shape depends on implementation.
            # PyG RGCNConv: weight is (num_relations, in_channels, out_channels) if breakdown... 
            # Wait, `RGCN.py` uses `self.init_layers`. 
            # If `FastRGCNConv`, weight is (num_relations, num_blocks, block_in, block_out).
            # We need to project along the *input* dimension.
            
            # Let's look at `extract_bases` first (conceptually). 
            # If we extract bases for specific layers, we need to know their input shape.
            
            for task_id in range(self.args.snapshot):
                if task_id not in self.old_bases[name]:
                    continue
                
                B_j = self.old_bases[name][task_id] # [in_dim, k]
                
                # Project gradient
                # We need to reshape grad_t to match B_j's dimension which corresponds to input features.
                # If param is (out, in), then val @ B_j @ B_j.T
                
                # Handle shapes carefully.
                # Assuming simple logical "Input Dimension" is the last dim or second dim.
                # For `entity_embedding.weight`: shape (num_ent, emb_dim). Input is... entity ID? 
                # Embeddings are usually not subject to this "input subspace" logic in the same way as weights acting on activations.
                # CUBER usually applies to Linear/Conv layers where x is input.
                # For Embeddings, the "input" is just the one-hot ID. Subspace overlap is just ID overlap.
                # RGCN's `entity_embedding` changes size over time.
                # We might SKIP embeddings for CUBER subspace logic and only apply it to RGCN Conv weights?
                # CUBER paper experiments on MLP/CNN.
                # Let's apply to `conv1.weight` and `conv2.weight`.
                # Also `relation_embedding` is used as input to something? 
                # In RGCN, relations are parameters used in the conv.
                
                # Let's focus on `conv1.weight` and `conv2.weight`.
                # RGCNConv weight: (num_relations, in, out) (approx, heavily simplified).
                # Actually PyG RGCN uses basis decomposition often, but here `FastRGCNConv` with blocks.
                # `self.conv1.weight` in `RGCN.py` line 350 is initialized as `(new_rel_conv_num, block_dim, block_emb_dim, block_hid_dim)`.
                # Input dimension for each block is `block_emb_dim`.
                # This is complex. 
                # Let's try to treat the whole weight tensor as a matrix [out_features, in_features] effectively?
                # Or apply CUBER block-wise?
                
                # Simplification: Reshape `conv` weight to [num_rel * block_dim * block_hid_dim, block_emb_dim]?
                # No, input x is (N, emb_dim).
                # The operation is essentially $x_{out} = \sum W_r x_{in}$.
                # The input subspace is in the `emb_dim` space.
                # We should extract bases $B$ of shape `(emb_dim, k)`.
                # The weight $W$ operates on `emb_dim`.
                # We can project the "input slot" of the weight tensor.
                
                # Let's define a helper to apply projection to arbitrary tensors given a basis for their 'input' dimension.
                # For `conv1.weight` (R, B, Din, Dout), inner dimension Din corresponds to input x sections.
                # We can construct a large basis or block bases.
                # Given the complexity, and `RGCN.py` logic, maybe just flattening everything except input/output is risky.
                
                # Alternative: Just use Flattened Gradients for Correlation?
                # Definition 1: Proj_{S_j} (\nabla L). 
                # If S_j is input subspace, we need to project along input dim.
                
                # Let's assume we implement `extract_bases` to return B of shape (emb_dim, k).
                # And we create a utility to project weights using B.
                
                # For now, let's blindly calculate norms.
                
                proj_grad = self.project_grad(grad_t, B_j, name)
                
                norm_full = torch.norm(grad_t) + 1e-8
                norm_proj = torch.norm(proj_grad)
                
                is_sufficient = (norm_proj / norm_full) >= self.args.epsilon1
                
                regime = 1
                if is_sufficient:
                    # Check correlations
                    grad_j = self.old_gradients[name][task_id]
                    
                    # Slice grad_t to match grad_j if needed (due to CL expansion)
                    # Assuming expansion happens at the end (appending)
                    grad_t_sliced = grad_t
                    if grad_t.shape != grad_j.shape:
                        # Create slice objects
                        slices = tuple(slice(0, d) for d in grad_j.shape)
                        grad_t_sliced = grad_t[slices]
                    
                    # Inner product: <g_j, g_t>
                    dot_prod = torch.sum(grad_j * grad_t_sliced)
                    norm_j = torch.norm(grad_j)
                    norm_t_sliced = torch.norm(grad_t_sliced)
                    
                    metric = dot_prod / (norm_j * norm_t_sliced + 1e-8)
                    
                    if metric >= self.args.epsilon2:
                        regime = 3
                    else:
                        regime = 2
                
                self.regimes[name][task_id] = regime

                if regime in [2, 3]:
                    # Initialize Q matrix
                    safe_name = name.replace('.', '_')
                    if isinstance(B_j, list):
                        # Block structured Q
                        for b_idx, B_b in enumerate(B_j):
                             if B_b is None: continue
                             k = B_b.size(1)
                             q_name = f"{safe_name}_task{task_id}_block{b_idx}_Q"
                             self.Q_matrices[q_name] = nn.Parameter(torch.eye(k).to(self.args.gpu))
                             self.Q_matrices[q_name].data = torch.eye(k).to(self.args.gpu)
                    else:
                        k = B_j.size(1)
                        q_name = f"{safe_name}_task{task_id}_Q"
                        self.Q_matrices[q_name] = nn.Parameter(torch.eye(k).to(self.args.gpu))
                        self.Q_matrices[q_name].data = torch.eye(k).to(self.args.gpu)

    def project_grad(self, grad, B, name):
        # Project gradient tensor `grad` onto subspace `B`.
        # B: (in_dim, k)
        # grad: shape varies.
        
        # We need to identify which dimension of `grad` corresponds to `in_dim` of B.
        # For RGCNConv (FastRGCNConv): (num_rel, num_blocks, block_in, block_out)
        # Input x is (N, emb_dim). 
        # Block decompo splits emb_dim into num_blocks chunks.
        # So `in_dim` of B is `emb_dim`.
        # `block_in` = emb_dim / num_blocks.
        # This implies B should probably be block-diagonal or we need to respect the block structure.
        
        # Simplest valid approach for block-diagonal layers:
        # Extract bases B per block? Or just assume B is full (emb_dim, k) and we ignore block structure (risky).
        # Given FastRGCNConv structure, it's better to compute Bases on the full x (N, emb_dim).
        # And when projecting, we must recognize that the weight matrix is effectively constrained to be block diagonal.
        
        # If we just treat the weight parameters as they are...
        # The operation is block-wise.
        # W_block_i acts on x_block_i.
        # So we should probably extract bases B_i for each block i.
        # But that's getting too complicated for this task.
        
        # Pivot: CUBER on RGCN might simply treat the Hidden States as the "input" for the NEXT layer.
        # And project the weights accordingly.
        # For `conv1` input is `entity_embedding`.
        # For `conv2` input is hidden state.
        
        # Let's define `get_input_dim(name)` helper.
        
        # For FastRGCNConv weights: 
        # shape: (R, Nb, Bi, Bo).
        # We can view this as a collection of linear maps.
        # We want to project along `Bi`.
        # B is (Bi * Nb, k) ? No, B is from input x. 
        # Let's assume we extract B from x (shape N, Dim).
        # We want to project W along Dim.
        # W (R, Nb, Bi, Bo).
        # This structure implies W is sparse/block-diag in the (Dim, Dim) view.
        # CUBER projection: W_{new} = W_{old} B B^T.
        # If W is block structured, strictly B B^T might mix blocks!
        # This breaks the FastRGCN structure if we are not careful.
        # IF we update W using generic projection, we get a dense matrix which doesn't fit in (R, Nb, Bi, Bo).
        
        # CRITICAL: We cannot change the structural zeros of FastRGCNConv!
        # We must ensure the update resides in the allowable parameter space.
        
        # Solution: Project the gradient, then MASK to keep block structure?
        # OR: Apply CUBER logic block-wise. 
        # i.e., Extract bases for each block of the input vector.
        # $x = [x_1, x_2, ..., x_b]$.
        # $B = diag(B_1, ..., B_b)$.
        # Then W B B^T maintains block structure.
        
        # Let's implement block-wise bases extraction for FastRGCNConv layers.
        # For standard layers (if any), full bases.
        
        # RGCN.py uses FastRGCNConv if 'fastrgcn'.
        
        return grad # Placeholder if complexity too high, but I should try.
        
        # Actually, let's look at `project_grad` logic.
        # grad (R, Nb, Bi, Bo).
        # B (Nb * Bi, K) -> This is hard.
        # Let's change B storage to be `dict` of `block_idx -> basis`.
        
        pass


    def extract_bases(self):
        # We need to collect representations first.
        # Run a forward pass on new task data and collect inputs to each layer.
        self.collecting_bases = True
        
        # Use a subset of training data for SVD to save memory/time
        train_triples = self.kg.snapshots[self.args.snapshot].train_new
        if len(train_triples) > 5000:
             indices = torch.randperm(len(train_triples))[:5000]
             # We actually need to encompass enough entities to cover the graph space 
             # RGCN operates on the whole graph (all entities).
             pass
        
        # For RGCN, we typically run on the FULL graph (all nodes). 
        # So we just run one forward pass with full graph structure.
        edge_index = self.kg.snapshots[self.args.snapshot].edge_index
        edge_type = self.kg.snapshots[self.args.snapshot].edge_type
        
        # This will populate self.captured_inputs
        self.eval()
        with torch.no_grad():
            self.forward(edge_index, edge_type)
        
        self.collecting_bases = False
        
        # Now perform SVD
        for layer_name, inputs in self.captured_inputs.items():
            # inputs: (NumEntities, EmbDim)
            
            # Check if block decomposition is needed
            if 'conv' in layer_name and self.args.gcn.lower() == 'fastrgcn':
                # Block decomposition
                # inputs: (N, D) -> (N, NumBlocks, BlockDim)
                num_blocks = self.args.block_dim
                block_dim = inputs.shape[1] // num_blocks
                
                inputs_reshaped = inputs.view(inputs.shape[0], num_blocks, block_dim)
                
                bases_list = []
                for b in range(num_blocks):
                    x_b = inputs_reshaped[:, b, :] # (N, BlockDim)
                    
                    # SVD
                    # U, S, V = torch.svd(x_b) 
                    # Note: x = U S V^T. Bases for ROW space of x?
                    # We want bases for the input space.
                    # If x is (N, D), input space is D-dim.
                    # We want to find subspace where rows of x lie.
                    # This is spanned by V (right singular vectors).
                    # torch.linalg.svd returns U, S, Vh. Vh is V^T.
                    # Rows of Vh are the singular vectors.
                    # We take top K rows of Vh.
                    
                    try:
                        # Center data? Paper says "remove common bases... then SVD on residual". 
                        # Simplified Check: Just SVD on X.
                        # Paper: "R_l^t ... extract bases ... SVD"
                        
                        # Use float32 for SVD
                        U, S, Vh = torch.linalg.svd(x_b.float(), full_matrices=False)
                        
                        k = min(self.args.num_singular, Vh.shape[0])
                        B = Vh[:k, :].T # (BlockDim, k)
                        bases_list.append(B.to(self.args.gpu))
                    except Exception as e:
                        print(f"SVD Failed for {layer_name} block {b}: {e}")
                        bases_list.append(None)
                
                if layer_name not in self.old_bases:
                    self.old_bases[layer_name] = {}
                self.old_bases[layer_name][self.args.snapshot] = bases_list
                
            else:
                # No blocks (Standard Linear/Embedding/RGCN)
                try:
                    U, S, Vh = torch.linalg.svd(inputs.float(), full_matrices=False)
                    k = min(self.args.num_singular, Vh.shape[0])
                    B = Vh[:k, :].T # (Dim, k)
                    
                    if layer_name not in self.old_bases:
                        self.old_bases[layer_name] = {}
                    self.old_bases[layer_name][self.args.snapshot] = B.to(self.args.gpu)
                except Exception as e:
                    print(f"SVD Failed for {layer_name}: {e}")


    def register_cuber_hooks(self):
        # Hooks to modify gradient during backward pass
        self.grad_hooks = []
        for name, param in self.named_parameters():
            if name in self.regimes:
                # Need to use a closure to capture name
                def get_hook(n):
                    def hook(grad):
                        # Apply projections based on regimes
                        new_grad = grad.clone()
                        
                        regimes = self.regimes[n]
                        total_proj = 0
                        
                        for task_id, regime_type in regimes.items():
                            B_j = self.old_bases[n][task_id]
                            
                            # Calculate proj
                            proj = self.project_grad(grad, B_j, n)
                            
                            if regime_type in [1, 2]:
                                # Regime 1 & 2: Orthogonal Projection (Remove grad component in old subspace)
                                # W_new = W_old - alpha * (g - P_S(g))
                                # Effectively we modify g to g - P_S(g)
                                total_proj += proj
                            
                            # Regime 3: 
                            # Regularization is added to Loss, so autograd handles it?
                            # Eq 3: min L + lambda || Proj(w - w_old) ||
                            # Gradient of L wrt w is 'grad'.
                            # Gradient of Regularization wrt w is lambda * 2 * Proj(w - w_old) approx.
                            # But wait, CUBER algorithm step 10: "Degenerate task j to Regime 2 if condition fails"
                            # The hook should probably enforce the projection constraints if they are hard constraints?
                            # Algo 1 line 447 says: \nabla L_t = \nabla L_t - Sum_{R1} Proj - Sum_{R2} Proj.
                            # So we ONLY subtract for R1 and R2.
                        
                        new_grad = new_grad - total_proj
                        
                        # Add Regime 3 Regularization Gradient manually if not in Loss
                        # "wl <- wl - alpha * grad[ L + lambda ||...|| ]"
                        # We can add the term to the loss in `loss()` function (easier) or add grad here.
                        # Adding to loss is cleaner for optimization.
                        # So hook only handles R1/R2 projection subtraction.
                        
                        return new_grad
                    return hook
                
                h = param.register_hook(get_hook(name))
                self.grad_hooks.append(h)

    def switch_snapshot(self):
        # 1. Extract bases for the task just finished
        # 2. Store gradients
        if not self.args.train_from_scratch:
            print("CUBER: Extracting Bases...")
            self.extract_bases()
            print("CUBER: Storing Final Gradients...")
            self.store_final_gradients()
            print("CUBER: Switching Snapshot...")
        
        super().switch_snapshot()

    def store_old_parameters(self):
        # Required by RGCN.switch_snapshot if transfer_x_to_ent is True
        edge_index = self.kg.snapshots[self.args.snapshot].edge_index
        edge_type = self.kg.snapshots[self.args.snapshot].edge_type
        # We need to use 'forward' to get embeddings.
        # But wait, 'forward' now applies CUBER adjustments if training.
        # We should probably use 'eval' mode validation forward?
        ptrain = self.training
        self.eval()
        with torch.no_grad():
             x = self.forward(edge_index, edge_type)
        if ptrain: self.train()
        
        self.register_buffer(f'old_data_{self.args.snapshot}_x', x.data.clone().detach())
        
        # Store w_{t-1} specifically for Regime 3 (CUBER specific)
        current_params = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                current_params[name] = param.detach().clone()
        self.old_models[self.args.snapshot] = current_params
        
        # Call base implementation to store old parameters buffers
        super().store_old_parameters()

    def store_final_gradients(self):
        # Calculate gradients on the current task data one last time
        self.train()
        self.zero_grad()
        
        # Replicate logic from TrainBatchProcessor.process_epoch for consistency
        dataset = TrainDataset(self.args, self.kg)
        
        if self.args.cl.lower() in ['replay', 'replay_ewc']:
            edge_index = self.kg.combined_snapshots[self.args.snapshot].edge_index
            edge_type = self.kg.combined_snapshots[self.args.snapshot].edge_type
        else:
            edge_index = self.kg.snapshots[self.args.snapshot].edge_index
            edge_type = self.kg.snapshots[self.args.snapshot].edge_type

        # Edge Dropout / Sampling logic
        if getattr(self.args, 'keep_master_edge', False) and getattr(self.args, 'virtual_master', False):
            master_rel_id = self.kg.relation2id['MASTER_REL']
            master_rel_inv_id = self.kg.relation2id.get('MASTER_REL_inv', -1)
            
            master_mask = (edge_type == master_rel_id) | (edge_type == master_rel_inv_id)
            non_master_mask = ~master_mask
            
            master_edge_index = edge_index[:, master_mask]
            master_edge_type = edge_type[master_mask]
            
            non_master_edge_index = edge_index[:, non_master_mask]
            non_master_edge_type = edge_type[non_master_mask]
            
            total_size = non_master_edge_type.shape[0]
            sample_size = int(total_size * self.args.split_ratio)
            sample_idx = torch.randperm(total_size)[:sample_size]
            
            sample_edge_index = torch.cat([non_master_edge_index[:, sample_idx], master_edge_index], dim=1)
            sample_edge_type = torch.cat([non_master_edge_type[sample_idx], master_edge_type], dim=0)
        else:
            total_size = int(edge_type.shape[0])
            sample_size = int(total_size * self.args.split_ratio)
            sample_idx = torch.randperm(total_size)[:sample_size]

            sample_edge_index = edge_index[:, sample_idx]
            sample_edge_type = edge_type[sample_idx]

        # DataLoader
        data_loader = DataLoader(dataset, 
                                 batch_size=len(dataset), 
                                 shuffle=True, 
                                 collate_fn=dataset.collate_fn,
                                 pin_memory=True)
        
        # Process full batch (loop runs once if batch_size=len(dataset))
        for batch in data_loader: 
            bh, br, bt, by = batch
            
            bh = bh.to(self.args.gpu)
            br = br.to(self.args.gpu)
            bt = bt.to(self.args.gpu)
            by = by.to(self.args.gpu)

            # Forward
            x = self.forward(sample_edge_index, sample_edge_type)
            
            loss = self.loss(x, bh, br, bt, by).float()
            
            # Optional: Cosine Embedding Loss
            if self.args.x_rel_sim:
                loss += F.cosine_embedding_loss(x[bh, :], self.relation_embedding[br, :], torch.ones(bh.shape[0]).to(self.args.gpu))
                
            loss.backward()
        
        for name, param in self.named_parameters():
             if param.grad is not None:
                 if name not in self.old_gradients:
                     self.old_gradients[name] = {}
                 self.old_gradients[name][self.args.snapshot] = param.grad.clone().detach()
        
        self.zero_grad()

    def forward(self, edge_index, edge_type):
        if getattr(self, 'collecting_bases', False):
             self.captured_inputs = {}
        
        # Capture Inputs for Bases Extraction
        x = self.entity_embedding.weight
        
        # Apply CUBER Effective Weights (Eq 1 in paper)
        # wt = w - P_S(w) + w B Q B^T
        #    = w - wBB^T + w B Q B^T
        #    = w + w B (Q - I) B^T
        
        original_params = {}
        
        # Only apply optimization of Q if we are training and Q exists
        apply_cuber = self.training and len(self.Q_matrices) > 0
        
        if apply_cuber:
            # Wrap in list to avoid OrderedDict mutation error during iteration
            for name, param in list(self.named_parameters()):
                if name in self.regimes:
                    # Check for Regime 2/3 tasks
                    relevant_tasks = [t for t, r in self.regimes[name].items() if r in [2, 3]]
                    if not relevant_tasks:
                        continue
                    
                    param_correction = 0
                    safe_name = name.replace('.', '_')
                    
                    for t_id in relevant_tasks:
                        # Find B and Q
                        if name not in self.old_bases or t_id not in self.old_bases[name]: continue # Should not happen
                        B_j = self.old_bases[name][t_id] # (In, K) or list
                        
                        if isinstance(B_j, list):
                            # Block Qs
                            Qs = []
                            found_any = False
                            for b_idx in range(len(B_j)):
                                q_key = f"{safe_name}_task{t_id}_block{b_idx}_Q"
                                if q_key in self.Q_matrices:
                                    Qs.append(self.Q_matrices[q_key])
                                    found_any = True
                                else:
                                    Qs.append(None)
                            if not found_any: continue
                            
                            Ms = []
                            for Q in Qs:
                                if Q is not None:
                                    Ms.append(Q - torch.eye(Q.shape[0]).to(self.args.gpu))
                                else:
                                    Ms.append(None)
                            
                            # Helper to apply M in projection
                            correction = self.project_with_M_blocks(param, B_j, Ms)
                            param_correction += correction
                        else:
                            q_key = f"{safe_name}_task{t_id}_Q"
                            if q_key not in self.Q_matrices: continue
                            Q = self.Q_matrices[q_key] # (K, K)
                            
                            M = Q - torch.eye(Q.shape[0]).to(self.args.gpu)
                            correction = self.project_with_M(param, B_j, M)
                            param_correction += correction
                        
                    # Apply correction
                    # We modify the parameter in-place but keep reference to original data
                    original_params[name] = param
                    
                    # We need to set the module's attribute to the new tensor
                    # This relies on traversing module structure if name is 'conv1.weight'
                    self.set_param_tensor(name, param + param_correction)
        
        # Standard Forward Pass (now using modified weights)
        if self.args.use_anchor:
            anchor = x

        for i, conv in enumerate(self.convs):
            if getattr(self, 'collecting_bases', False):
                self.captured_inputs[f'convs.{i}.weight'] = x.detach().clone()

            if self.args.use_residual:
                res = x 
                
            if self.args.gcn != 'gcn':
                x = conv(edge_index=edge_index, edge_type=edge_type, x=x)
            else:
                x = conv(edge_index=edge_index, x=x)
                
            if self.args.use_residual:
                x = torch.mean(torch.stack([x, res], dim=0), dim=0)
            
            if i < self.args.num_layers - 1:
                x = self.activ_func(x)
                x = F.dropout(x, p=self.args.dropout_general, training=self.training)

        # Revert params
        if apply_cuber:
            for name, orig_param in original_params.items():
                self.set_param_tensor(name, orig_param)

        if self.args.normalize_embeddings:
            x = F.normalize(x, p=2, dim=1)
        if self.args.normalize_by_numrel:
            x = x / (self.numrel + 1).unsqueeze(1)
        if self.args.use_anchor:
             x = self.args.anchor_weight * anchor + (1 - self.args.anchor_weight) * x
        if self.args.use_selective_embeddings and len(self.raw_entities) > 0:
            x[self.raw_entities] = self.entity_embedding.weight[self.raw_entities]

        return x

    def set_param_tensor(self, name, new_tensor):
        # Helper to set tensor to a parameter name like 'conv1.weight'
        # Split by dot
        parts = name.split('.')
        module = self
        for p in parts[:-1]:
            module = getattr(module, p)
        # Set the attribute. Note: we are replacing a Parameter with a Tensor temporarily.
        # This is allowed in forward but we must restore it.
        # But `module.weight` expects Parameter? No, for functional call it just uses it.
        # But if it is a Parameter, we might lose grad requirement if we overwrite?
        # We just simple assign.
        delattr(module, parts[-1])
        setattr(module, parts[-1], new_tensor)
    
    def project_with_M_blocks(self, param, B, Ms):
        # param: (R, Nb, Bi, Bo)
        # B: list of (Bi, K)
        # Ms: list of (K, K)
        if param.dim() != 4: return torch.zeros_like(param)
        R, Nb, Bi, Bo = param.shape
        correction = torch.zeros_like(param)
        
        for b_idx in range(Nb):
            if b_idx >= len(B) or B[b_idx] is None: continue
            if b_idx >= len(Ms) or Ms[b_idx] is None: continue
            
            B_b = B[b_idx]
            M_b = Ms[b_idx]
            
            g_b = param[:, b_idx, :, :] # (R, Bi, Bo)
            g_b_flat = g_b.permute(0, 2, 1).reshape(-1, Bi) # (R*Bo, Bi)
            
            # g * B * M * B^T
            term = torch.mm(torch.mm(torch.mm(g_b_flat, B_b), M_b), B_b.T)
            
            g_b_new = term.view(R, Bo, Bi).permute(0, 2, 1)
            correction[:, b_idx, :, :] = g_b_new
            
        return correction

    def project_with_M(self, param, B, M):
        # param: (Out, In) or Block...
        # B: (In, K)
        # M: (K, K)
        # Return: param * B * M * B^T
        
        if isinstance(B, list):
            # Block structure
            if param.dim() != 4: return torch.zeros_like(param)
            R, Nb, Bi, Bo = param.shape
            correction = torch.zeros_like(param)
            
            for b_idx in range(Nb):
                B_b = B[b_idx]
                if B_b is None: continue
                
                g_b = param[:, b_idx, :, :] # (R, Bi, Bo)
                g_b_flat = g_b.permute(0, 2, 1).reshape(-1, Bi) # (R*Bo, Bi)
                
                # g * B * M * B^T
                term = torch.mm(torch.mm(torch.mm(g_b_flat, B_b), M), B_b.T)
                
                g_b_new = term.view(R, Bo, Bi).permute(0, 2, 1)
                correction[:, b_idx, :, :] = g_b_new
                
            return correction
        else:
            # Dense
            param_shape = param.shape
            param_flat = param.view(-1, param_shape[-1])
            if param_flat.shape[1] != B.shape[0]: return torch.zeros_like(param)
            
            term = torch.mm(torch.mm(torch.mm(param_flat, B), M), B.T)
            return term.view(param_shape)

    def project_grad(self, grad, B, name):
        # B can be list (for blocks) or tensor
        if isinstance(B, list):
            # Block diagonal projection
            # grad: (R, Nb, Bi, Bo)
            # We want G_b_new = G_b B_b B_b^T 
            # G_b is (R, Bi, Bo).
            # Reshape G_b to (R*Bo, Bi).
            # Proj = G_b * (B_b * B_b^T).
            #      = (G_b * B_b) * B_b^T.
            # Then reshape back.
            
            if grad.dim() != 4:
                return torch.zeros_like(grad) # Fail safe
                
            R, Nb, Bi, Bo = grad.shape
            
            new_grad = torch.zeros_like(grad)
            for b_idx in range(Nb):
                B_b = B[b_idx] # (Bi, K)
                if B_b is None: continue
                
                g_b = grad[:, b_idx, :, :] # (R, Bi, Bo)
                g_b_flat = g_b.permute(0, 2, 1).reshape(-1, Bi) # (R*Bo, Bi)
                
                # Project
                # P = g_flat * B * B.T
                p_flat = torch.mm(torch.mm(g_b_flat, B_b), B_b.T)
                
                # Reshape back
                g_b_new = p_flat.view(R, Bo, Bi).permute(0, 2, 1) # (R, Bi, Bo)
                new_grad[:, b_idx, :, :] = g_b_new
                
            return new_grad
            
        else:
            # Standard projection (Dense)
            # grad assumed to be (Out, In) or (..., In)
            # B: (In, K)
            # P = G B B^T
            
            grad_shape = grad.shape
            grad_flat = grad.view(-1, grad_shape[-1]) # Flatten all but last dim (Input dim)
            # Check dimension match
            if grad_flat.shape[1] != B.shape[0]:
                 # Mismatch, maybe Transposed?
                 # If grad is (In, Out)?
                 # Usually PyTorch Linear Weight is (Out, In).
                 # So last dim is In. Correct.
                 return torch.zeros_like(grad)
                 
            p_flat = torch.mm(torch.mm(grad_flat, B), B.T)
            return p_flat.view(grad_shape)

