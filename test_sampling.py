import torch
num_old_ent = 100
num_old_rel = 10
args_gpu = 'cpu'
args_augment_batch_size = 32

seen_indices = torch.empty(0, dtype=torch.long, device=args_gpu)
max_possible_pairs = num_old_ent * ((num_old_rel + 1) // 2)

heads = torch.randint(0, num_old_ent, (args_augment_batch_size * 2,), device=args_gpu)
rels = torch.randint(0, (num_old_rel + 1) // 2, (args_augment_batch_size * 2,), device=args_gpu) * 2

pair_indices = heads * num_old_rel + rels
unique_indices = torch.unique(pair_indices)

mask = ~torch.isin(unique_indices, seen_indices)
unique_indices = unique_indices[mask][:args_augment_batch_size]

seen_indices = torch.cat([seen_indices, unique_indices])

heads_recovered = unique_indices // num_old_rel
rels_recovered = unique_indices % num_old_rel

print(heads_recovered.shape, rels_recovered.shape)
assert (heads_recovered * num_old_rel + rels_recovered == unique_indices).all()
print("Success!")
