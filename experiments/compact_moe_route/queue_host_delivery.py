"""Pinned host token delivery for the fixed-output queue benchmark."""

from collections import deque
from dataclasses import dataclass
from threading import Condition, Thread
from time import perf_counter

import torch


@dataclass
class TokenPacket:
    targets: tuple
    values: torch.Tensor
    ready: torch.cuda.Event


class QueueHostDelivery:
    """Deliver ready packets while preserving the output order of each request."""

    def __init__(self, quotas):
        self.quotas = tuple(quotas)
        self.values = torch.empty(sum(self.quotas), dtype=torch.int64, pin_memory=True)
        self.tokens = [[] for _ in self.quotas]
        self.times = [[] for _ in self.quotas]
        self.used = 0
        self.packets = 0
        self.next_step = [0] * len(self.quotas)
        self.incoming = deque()
        self.condition = Condition()
        self.closed = False
        self.aborted = False
        self.failure = None
        self.thread = Thread(target=self.observe)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, _value, _traceback):
        with self.condition:
            self.aborted = True
            self.condition.notify()
        self.thread.join()

    def publish(self, entries):
        if not entries:
            return
        targets = tuple((logical, step) for logical, step, _ in entries)
        if len({logical for logical, _ in targets}) != len(targets):
            raise ValueError("Publish at most one token per request in a packet")
        for logical, step in targets:
            if not 0 <= logical < len(self.quotas) or not step == self.next_step[logical] < self.quotas[logical]:
                raise ValueError("Publish each request's tokens in order within its output quota")
        for logical, _ in targets:
            self.next_step[logical] += 1
        tensors = [token.view(1) for _, _, token in entries]
        stream = torch.cuda.current_stream()
        for tensor in tensors:
            tensor.record_stream(stream)
        source = tensors[0] if len(tensors) == 1 else torch.cat(tensors)
        values = self.values[self.used:self.used + len(targets)]
        self.used += len(targets)
        self.packets += 1
        values.copy_(source, non_blocking=True)
        ready = torch.cuda.Event()
        ready.record()
        with self.condition:
            self.incoming.append(TokenPacket(targets, values, ready))
            self.condition.notify()

    def observe(self):
        pending = []
        try:
            while True:
                with self.condition:
                    if not pending and not self.incoming and not self.closed and not self.aborted:
                        self.condition.wait()
                    if self.aborted:
                        return
                    pending.extend(self.incoming)
                    self.incoming.clear()
                    if self.closed and not pending:
                        return
                pending = [packet for packet in pending if not self.deliver_if_ready(packet)]
                if pending:
                    with self.condition:
                        if not self.incoming and not self.aborted:
                            self.condition.wait(0.0001)
        except BaseException as error:
            self.failure = error

    def deliver_if_ready(self, packet):
        if any(len(self.tokens[logical]) != step for logical, step in packet.targets) or not packet.ready.query():
            return False
        tokens = packet.values.tolist()
        delivered = perf_counter()
        for (logical, _), token in zip(packet.targets, tokens, strict=True):
            self.tokens[logical].append(token)
            self.times[logical].append(delivered)
        return True

    def finish(self):
        if self.used != self.values.numel():
            raise RuntimeError("Pinned delivery received an incomplete queue")
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.thread.join()
        if self.failure is not None:
            raise RuntimeError("Pinned delivery failed") from self.failure
        if tuple(map(len, self.tokens)) != self.quotas:
            raise RuntimeError("Pinned delivery returned an incomplete queue")
        return self.tokens, self.times
