"""Progress reporting and bounded uniform random-priority sampling."""
import time
import numpy as np


class Progress:
    def __init__(self, label, total, interval=5):
        self.label, self.total, self.interval = label, total, interval
        self.started = self.last = time.monotonic()

    def update(self, completed):
        now = time.monotonic()
        if completed != 1 and completed != self.total and now-self.last < self.interval:
            return
        elapsed = now-self.started
        rate = completed/max(elapsed, 1e-9)
        remaining = (self.total-completed)/max(rate, 1e-9)
        print(f"{self.label}: {completed:,}/{self.total:,} blocks ({completed/self.total:.1%}); "
              f"elapsed {elapsed:.0f}s; estimated remaining {remaining:.0f}s; {rate:.2f} blocks/s", flush=True)
        self.last = now


class PrioritySampler:
    """Retain the globally smallest random priorities; filter before concatenation."""
    def __init__(self, capacity, dimensions, seed):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.values = np.empty((0, dimensions), dtype=np.float64)
        self.keys = np.empty(0)
        self.threshold = float("inf")

    def update(self, values):
        priorities = self.rng.random(len(values))
        if len(self.keys) == self.capacity:
            accept = priorities < self.threshold
            if not accept.any():
                return
            priorities, values = priorities[accept], values[accept]
        if not len(priorities):
            return
        self.keys = np.concatenate((self.keys, priorities))
        self.values = np.concatenate((self.values, values))
        if len(self.keys) > self.capacity:
            keep = np.argpartition(self.keys, self.capacity-1)[:self.capacity]
            self.keys, self.values = self.keys[keep], self.values[keep]
        if len(self.keys) == self.capacity:
            self.threshold = self.keys.max()
