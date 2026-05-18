import numpy as np
import scipy.stats as stats

num_entities = 10
s0 = np.array([8, 9, 2, 3, 4, 5, 6, 7, 10, 1])
st = np.array([10, 8, 3, 4, 5, 6, 7, 2, 9, 1])
target = 0 # initially score 8 (rank 3), then score 10 (rank 1)

print("target score 0:", s0[target])
print("target score t:", st[target])

D_good_1 = np.sum((s0[target] < s0) & (st[target] > st))

rank0 = np.sum(s0 > s0[target]) + 1
rankt = np.sum(st > st[target]) + 1
print("Rank 0:", rank0, "Rank t:", rankt)
print("D_good_1:", D_good_1)

