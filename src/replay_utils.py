import torch
import numpy as np

from torch_geometric.utils import degree

import os
import math
from tqdm import tqdm
import numpy as np

from src.parse_args import args
from src.utils import build_edge_index

def similarity(x, y, eps=1e-08):
    '''
    Defined as Cosine similarity. Could be edited afterwards. 

    '''
    div = np.linalg.norm(x) * np.linalg.norm(y)
    if abs(div) < eps:
        return np.dot(x, y) / eps
    return np.dot(x, y) / div

def penalize(important, source, target):
    '''
    whether we should penalize the cost about the edge or not

    Returns 
    ------------------
    True : bool
        should penalize 
    False : bool
        should not penalize
    '''
    if source in important or target in important:
        return True
    return False

def edge_cost(important, embeddings, source, target):
    if source == target:
        return 0
    d = similarity(embeddings[source].cpu().detach().numpy(), embeddings[target].cpu().detach().numpy())
    # Penalty 부여, 무슨 기준으로 해야 할까... , penalize()에서 정의하자 
    # 100도 다른 값으로 할 수도 있을 듯 ?? 
    if penalize(important, source, target):
        return 100 - d
    return -d

def find_edge_type(edge_index, edge_type, src, dst):
    for i in range(edge_index.shape[1]):
        source, dest = edge_index[0, i], edge_index[1, i]
        if source == src and dest == dst:
            return edge_type[i]
    return None

def get_contributions(edge_index, cluster2node, N):
    deg = np.array(degree(edge_index[0], num_nodes=N).cpu().detach()) # (num_nodes)

    num_clusters = len(cluster2node)
    contributions = []

    for i in range(num_clusters):
        members = cluster2node[i]
        
        member_deg = deg[members]
        total_degree = sum(member_deg)

        cont = np.sqrt(member_deg / total_degree) # (num_members)
        cont = torch.tensor(cont).unsqueeze(1) # (num_members, 1)
        
        contributions.append(cont)

    return contributions


# def get_num_nodes(edge_index):
#     """
#     Get the number of nodes including both entities & clusters from the given edge_index 
#     """
#     N = 0
#     nodes = set()
#     for i in range(len(edge_index)):
#         nodes.add(edge_index[i][0])
#         nodes.add(edge_index[i][1])
#     N = len(nodes)
#     return N



def find(data, i):
    # print (data[i], i)
    if i != data[i]:
        data[i] = find(data, data[i])
    return data[i]

def union(data, i, j):
    # print (i,j)
    pi, pj = find(data, i), find(data, j)
    if pi != pj:
        data[pi] = pj
        return False
    return True

def merge_nodes_true(N, importance, edge_index):
    important_nodes = [k for k, v in sorted(importance.items(), key=lambda item: item[1], reverse=True)[:args.cluster_num]] # 100은 변경하면서 실험해봐야 됨 
    cluster2node = dict()

    src, dst = edge_index

    for node in important_nodes:
        neighbors = src[dst == node]
        cluster2node[node] = neighbors
    
    return cluster2node

def merge_nodes_simple(N, importance, edge_index):
    """
    A more simple design for creating clusters. 
    Creates the cluster from the neighboring nodes of the important nodes. 

    Returns
    ----------
    cluster2node : dict
        the key is the node id of the centering node of the cluster \\
        the value is a tensor that contains the neighboring nodes of the centering node 
    """
    important_nodes = [k for k, v in sorted(importance.items(), key=lambda item: item[1], reverse=True)[:args.cluster_num]] # 100은 변경하면서 실험해봐야 됨 
    cluster2node = dict()

    src, dst = edge_index

    for node in important_nodes:
        neighbors_out = dst[src == node]
        neighbors_in = src[dst == node]
        neighbors = torch.unique(torch.cat([neighbors_out, neighbors_in])).to(args.gpu)
        cluster2node[node] = neighbors
    
    return cluster2node

def merge_nodes(N, edge_index, edge_costs, r):
    """
    Generates a matching greedily by selecting at each iteration the edge
    with the largest weight and then removing all adjacent edges from the
    candidate set.

    Parameters
    ----------
    N : int
        the number of nodes in the given graph 
    edge_index : list
        edge_index of the given graph 
    edge_costs : np.array(M)
        a weight for each edge
    r : float
        The desired dimensionality reduction (r = 1 - n/N) \\
        How much to be reduced. 

    Returns
    ----------
    reduced_nodes : list
        각 cluster에 해당되는 list를 담는 list, 각 cluster에 해당되는 list에는 cluster에 포함돼있는 node들의 idx가 담겨있음 

    Notes:
    * The complexity of this is O(M)
    * Depending on G, the algorithm might fail to return ratios>0.3
    """

    idx = np.argsort(edge_costs)
    # idx = np.argsort(weights)[::-1]
    edge_index = edge_index[:, idx] # (2, len(idx))

    # the candidate edge set
    candidate_edge_index = edge_index.T.tolist() # (len(idx), 2)

    # which vertices have been selected
    # marked = np.zeros(N, dtype=np.int32)
    marked = np.array([i for i in range(N)], dtype=np.int32)

    n, n_target = N, (1 - r) * N # n_target is the desired size of the reduced graph 
    # while len(candidate_edge_index) > 0:
    #     # pop a candidate edge
    #     [i, j] = candidate_edge_index.pop(0)
    #     # check if marked
    #     if i == j:
    #         continue
    #     if not union(marked, i, j):
    #         n -= 1
    #     # termination condition
    #     if n <= n_target:
    #         break
    for i, j in tqdm(candidate_edge_index, desc="Processing edges & merge_nodes"):
        if i == j:
            continue
        if not union(marked, i, j):
            n -= 1
        if n <= n_target:
            break

    cluster2node = [[] for i in range(N)]
    node2cluster = [-1 for i in range(N)]
    cluster_idx = 0
    for i in range(N):
        cluster2node[find(marked, i)].append(i)
    cluster2node = list(filter(lambda x: len(x) >= 2, cluster2node))
    for nodes in tqdm(cluster2node, desc="node2cluster gen"):
        for node in nodes:
            node2cluster[node] = cluster_idx
        cluster_idx += 1
    cluster2node = [np.array(cluster2node[i]) for i in range(len(cluster2node))]
    return cluster2node, node2cluster