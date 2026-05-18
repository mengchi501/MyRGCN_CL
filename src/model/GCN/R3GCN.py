from src.model.GCN.R2GCN import R2GCN
from src.model.GCN.replayRGCN import ReplayRGCN

class R3GCN(R2GCN, ReplayRGCN):
    def __init__(self, args, kg, ss_id=0):
        R2GCN.__init__(self, args, kg)
        ReplayRGCN.__init__(self, args, kg)

