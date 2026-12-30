"""Memory-bounded FP32 AdamW and row-wise stable sorting."""
from datetime import datetime
import torch

def log(*args):
    print(datetime.now().astimezone().isoformat(timespec='seconds'), *args, flush=True)

class SharedGPUAdamW(torch.optim.AdamW):
    """Use the original CUDA AdamW kernels, storing optimizer moments on CPU between updates."""
    def __init__(self, params, **kwargs):
        super().__init__(params, foreach=False, **kwargs)
        self.chunk_size = 96 if sum(p.numel() for g in self.param_groups for p in g["params"]) > 200_000_000 else 12

    def move_moments(self, params, device):
        for p in params:
            state = self.state.get(p)
            if state:
                for key in ("exp_avg", "exp_avg_sq"):
                    state[key] = state[key].to(device)

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None and len(self.param_groups)==1
        group, = self.param_groups
        params = group["params"]
        try:
            # Each parameter gets exactly one ordinary FP32 AdamW update.
            for start in range(0,len(params),self.chunk_size):
                chunk = params[start:start+self.chunk_size]
                group["params"] = chunk
                self.move_moments(chunk, chunk[0].device)
                super().step()
                self.move_moments(chunk, "cpu")
        finally:
            group["params"] = params

def install_windowed_ranking():
    from non_top_1_privacy_transfer.models.reference import rank_ids
    from non_top_1_privacy_transfer.training import losses

    def rank_by_rows(logits, lo, hi):
        # Rows are independent. Copy each slice to release the full argsort workspace.
        return torch.cat([rank_ids(part, lo, hi).clone() for part in logits.split(32, dim=0)], dim=0)

    losses.rank_ids = rank_by_rows
    log("Stable vocabulary sorting in groups of 32 prediction positions")
