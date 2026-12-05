"""Pinned host token delivery for the fixed-output queue benchmark."""

from collections import deque
from dataclasses import dataclass
from queue import SimpleQueue
from threading import Condition, Thread
from time import perf_counter, thread_time

import torch


@dataclass
class TokenPacket:
    targets: tuple
    values: torch.Tensor
    ready: torch.cuda.Event


class QueueHostDelivery:
    """Deliver ready packets while preserving the output order of each request."""

    def __init__(self, quotas, producer_streams=(), *, reorder_tokens=False):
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
        self.mailboxes = {stream.cuda_stream: SimpleQueue() for stream in producer_streams}
        self.reorder = [{} for _ in self.quotas] if self.mailboxes or reorder_tokens else None
        if self.mailboxes:
            tasks = [(self.await_packets, (mailbox,)) for mailbox in self.mailboxes.values()]
        else:
            tasks = [(self.observe, ())]
        self.worker_cpu_seconds = [0.0] * len(tasks)
        self.workers = [Thread(target=self.measure_worker, args=(index, worker, args))
                        for index, (worker, args) in enumerate(tasks)]

    def measure_worker(self, index, worker, args):
        begin = thread_time()
        try:
            worker(*args)
        finally:
            self.worker_cpu_seconds[index] = thread_time() - begin

    def __enter__(self):
        for worker in self.workers:
            worker.start()
        return self

    def __exit__(self, exc_type, _value, _traceback):
        self.stop(abort=True)

    def stop(self, *, abort):
        with self.condition:
            if self.closed:
                return
            self.closed = True
            self.aborted = abort
            self.condition.notify_all()
        for mailbox in self.mailboxes.values():
            mailbox.put(None)
        for worker in self.workers:
            worker.join()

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
        ready = torch.cuda.Event(blocking=bool(self.mailboxes))
        ready.record(stream)
        packet = TokenPacket(targets, values, ready)
        if self.mailboxes:
            self.mailboxes[stream.cuda_stream].put(packet)
        else:
            with self.condition:
                self.incoming.append(packet)
                self.condition.notify()

    def await_packets(self, mailbox):
        try:
            while not self.aborted:
                packet = mailbox.get()
                if packet is None:
                    return
                packet.ready.synchronize()
                self.accept_reordered(packet)
        except BaseException as error:
            with self.condition:
                self.failure = error

    def accept_reordered(self, packet):
        tokens = packet.values.tolist()
        with self.condition:
            if self.aborted:
                return
            delivered = perf_counter()
            for (logical, step), token in zip(packet.targets, tokens, strict=True):
                waiting = self.reorder[logical]
                waiting[step] = token
                sequence = self.tokens[logical]
                while len(sequence) in waiting:
                    sequence.append(waiting.pop(len(sequence)))
                    self.times[logical].append(delivered)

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
        if self.reorder is None and any(len(self.tokens[logical]) != step for logical, step in packet.targets):
            return False
        if not packet.ready.query():
            return False
        if self.reorder is not None:
            self.accept_reordered(packet)
            return True
        tokens = packet.values.tolist()
        delivered = perf_counter()
        for (logical, _), token in zip(packet.targets, tokens, strict=True):
            self.tokens[logical].append(token)
            self.times[logical].append(delivered)
        return True

    def finish(self):
        if self.used != self.values.numel():
            raise RuntimeError("Pinned delivery received an incomplete queue")
        self.stop(abort=False)
        if self.failure is not None:
            raise RuntimeError("Pinned delivery failed") from self.failure
        if tuple(map(len, self.tokens)) != self.quotas:
            raise RuntimeError("Pinned delivery returned an incomplete queue")
        return self.tokens, self.times
