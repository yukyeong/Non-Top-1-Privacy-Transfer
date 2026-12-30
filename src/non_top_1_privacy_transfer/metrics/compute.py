"""Measured time, memory and supported-operation FLOP counts; no hardware estimates."""
from contextlib import contextmanager
import time
import torch


@contextmanager
def measure(device, enabled=True):
    """Count dispatched ops supported by the installed PyTorch FlopCounterMode."""
    report = {}
    if not enabled:
        yield report
        return
    from torch.utils.flop_counter import FlopCounterMode
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    counter = FlopCounterMode(display=False)
    with counter:
        yield report
    if cuda:
        torch.cuda.synchronize(device)
    report.update(seconds=time.perf_counter()-start, device=str(device),
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                  torch_version=str(torch.__version__), coverage="torch-supported operators only",
                  counted_flops=int(counter.get_total_flops()),
                  ops={str(k): int(v) for k,v in counter.get_flop_counts().get("Global",{}).items()})
