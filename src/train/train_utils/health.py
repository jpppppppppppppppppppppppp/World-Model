"""Fail together on invalid losses and report stalls before the NCCL timeout."""

import faulthandler
import logging
from itertools import islice

import torch
import torch.distributed as dist


def check_finite_loss(loss, *, phase, step):
    # Every rank must make the same decision before entering DDP backward.
    invalid = (~torch.isfinite(loss.detach())).any().to(dtype=torch.int32)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
    if invalid.item():
        raise FloatingPointError(
            f"Non-finite loss on at least one rank: phase={phase}, step={step}, "
            f"local_loss={loss.detach().item()}"
        )


def watched_batches(loader, limit, *, phase, rank, timeout=300):
    """Watch both data fetching and the caller's work on each yielded batch."""
    batches = loader if limit is None else islice(loader, limit)
    iterator = None
    try:
        if timeout > 0:
            faulthandler.dump_traceback_later(timeout, repeat=True)
        iterator = iter(batches)
        step = 0
        while True:
            logging.debug("rank=%s phase=%s batch=%s waiting for data", rank, phase, step)
            try:
                batch = next(iterator)
            except StopIteration:
                return
            logging.debug("rank=%s phase=%s batch=%s data ready", rank, phase, step)
            yield step, batch
            step += 1
            if timeout > 0:
                faulthandler.dump_traceback_later(timeout, repeat=True)
    except Exception:
        logging.exception("rank=%s phase=%s batch processing failed", rank, phase)
        raise
    finally:
        if timeout > 0:
            faulthandler.cancel_dump_traceback_later()
