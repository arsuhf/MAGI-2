# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Running the transformer on one GPU that does not hold it: the INT4 experts, 90% of the weights, are streamed from
the checkpoint to page-locked host memory and from there to the GPU. The other weights stay on the GPU.

The layers run in the same order at every step, so what is needed next is always known, and each layer has a home:

* the GPU: loaded once;
* the host: loaded once, copied to the GPU at every step;
* the disk: read and copied at every step.

A layer is in one place only. Keeping some layers for good and streaming the others is what a cyclic order calls for: a
window sliding over all of them would read every layer at every step, whatever its size. The layers of a home are spread
evenly, so that the reads and copies have the compute time of the layers in between to hide in.

Two threads work ahead of the model, wrapping around into the next step (and request): one reads the layers into free
host slots, one copies them into the GPU's ring of slots. A layer's bytes are one run of its shard, read with direct I/O
as they are to where they are copied from; the kernels take them in that form
(:class:`inference.model.experts_int4.Int4Weight`)."""

from __future__ import annotations

import itertools
import json
import mmap
import os
import queue
import struct
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Iterator, Optional

import torch

from inference.common.magi2_config import OffloadConfig
from inference.model.experts_int4 import Int4Weight
from inference.utils import print_rank_0

# What the kernels allocate at the peak, over the weights (measured at 115k to 433k tokens), and some room.
_PEAK_BYTES, _PEAK_BYTES_PER_TOKEN, _MARGIN_BYTES = 4.5e9, 0.079e6, 4e9
# What the Wan2.2 VAE takes to decode 15 s at 720p, with the layers of the transformer still in place.
_DECODE_BYTES = 18e9
_BLOCK = 4096  # alignment of direct I/O
_CHUNK = 16 << 20
_DTYPES = {"U8": torch.uint8, "BF16": torch.bfloat16}


@dataclass
class _Extent:
    """The run of a shard that holds a layer's expert tensors, widened to whole blocks."""

    path: str
    start: int
    size: int
    tensors: dict[str, tuple[int, torch.dtype, list[int]]]  # name -> (offset in the run, dtype, shape)


def _extent(path: str, names: list[str]) -> _Extent:
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    spans = {name: [8 + length + at for at in header[name]["data_offsets"]] for name in names}
    first, last = min(a for a, _ in spans.values()), max(b for _, b in spans.values())
    if last - first != sum(b - a for a, b in spans.values()):
        raise ValueError(f"{path}: the expert tensors of a layer are not contiguous")
    start = first // _BLOCK * _BLOCK
    size = -(-(last - start) // _BLOCK) * _BLOCK
    tensors = {n: (a - start, _DTYPES[header[n]["dtype"]], header[n]["shape"]) for n, (a, _) in spans.items()}
    return _Extent(path, start, size, tensors)


class _HostSlot:
    """Page-locked host memory for one layer."""

    def __init__(self, size: int) -> None:
        self.map = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        self.map.madvise(mmap.MADV_HUGEPAGE)
        self.bytes = torch.frombuffer(self.map, dtype=torch.uint8)
        torch.cuda.check_error(torch.cuda.cudart().cudaHostRegister(self.bytes.data_ptr(), size, 0))
        self.copied: Optional[torch.cuda.Event] = None  # the last copy out of it

    def close(self) -> None:
        torch.cuda.cudart().cudaHostUnregister(self.bytes.data_ptr())


@dataclass
class _GpuSlot:
    bytes: torch.Tensor
    ready: Optional[torch.cuda.Event] = None  # the copy into it
    released: Optional[torch.cuda.Event] = None  # the last kernel that read it


@dataclass
class _Layer:
    extent: _Extent
    home: str = "disk"
    host: queue.Queue = field(default_factory=lambda: queue.Queue())  # its host slot, once per read
    gpu: Future = field(default_factory=Future)  # its GPU slot, for good


def _spread(items: list[int], count: int) -> set[int]:
    """``count`` of ``items``, evenly spaced."""
    return {item for i, item in enumerate(items) if (i + 1) * count // len(items) > i * count // len(items)}


class ExpertStreamer:
    """The experts of the MoE layers, in their order. Each step calls :meth:`experts` once per layer."""

    def __init__(
        self, files: list[tuple[str, dict[str, str]]], config: OffloadConfig, device: torch.device, tokens: int = 0
    ) -> None:
        """files: every MoE layer's shard and its expert tensors, {"w13_q": name, ...}. tokens: the longest sequence to
        leave room for when ``config.gpu_layers`` is None. Every other weight must be on the GPU already."""
        self.device, self.config = device, config
        self.layers = [_Layer(_extent(path, list(names.values()))) for path, names in files]
        self.names = [names for _, names in files]
        self.size = max(layer.extent.size for layer in self.layers)
        self._place(config.gpu_layers or self._fit(tokens))

        ring = [i for i, layer in enumerate(self.layers) if layer.home != "gpu"]
        homes = [layer.home for layer in self.layers]
        slots = homes.count("gpu") + (config.gpu_ring if ring else 0)
        memory = [_GpuSlot(torch.empty(self.size, dtype=torch.uint8, device=device)) for _ in range(slots)]
        self._own = {i: memory.pop() for i, home in enumerate(homes) if home == "gpu"}
        self._free_gpu: queue.Queue = queue.Queue()
        for slot in memory:
            self._free_gpu.put(slot)
        self._ready: queue.Queue = queue.Queue()  # (layer, slot) of the copies into the ring, in their order
        self._free_host: queue.Queue = queue.Queue()
        self._host_slots: list[_HostSlot] = []
        self._next = 0
        self._waits: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.read_bytes, self.read_seconds = 0, 0.0

        self._error: Optional[BaseException] = None
        self._closed = threading.Event()
        self._io = ThreadPoolExecutor(config.io_threads, thread_name_prefix="offload-io")
        work = (self._pin, self._read_layers, lambda: self._copy_layers(ring))
        self._threads = [threading.Thread(target=self._guard, args=(w,), daemon=True) for w in work]
        for thread in self._threads:
            thread.start()
        print_rank_0(
            f"[offload] {len(homes)} expert layers of {self.size / 1e9:.2f} GB: {homes.count('gpu')} on the GPU, "
            f"{homes.count('host')} on the host, {homes.count('disk')} on disk; {slots} GPU slots, "
            f"{self._num_host} host slots"
        )

    def _fit(self, tokens: int) -> int:
        """The GPU slots there is room for next to a sequence of ``tokens``."""
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info(self.device)[0]
        needed = max(_PEAK_BYTES + _PEAK_BYTES_PER_TOKEN * tokens + _MARGIN_BYTES, _DECODE_BYTES)
        slots = int((free - needed) // self.size)
        if slots < self.config.gpu_ring:
            raise ValueError(
                f"{tokens} tokens need about {needed / 1e9:.0f} GB next to {self.config.gpu_ring} slots of "
                f"{self.size / 1e9:.1f} GB, {free / 1e9:.0f} GB are free: ask for a shorter or smaller clip"
            )
        return min(slots, len(self.layers))

    def _place(self, gpu_layers: int) -> None:
        """Give every layer its home, within ``gpu_layers`` and ``ram_layers`` slots, the rings included."""
        cfg, everything = self.config, list(range(len(self.layers)))
        on_gpu = len(everything) if gpu_layers >= len(everything) else gpu_layers - cfg.gpu_ring
        if on_gpu < 0:
            raise ValueError(f"offload.gpu_layers ({gpu_layers}) must hold the ring of {cfg.gpu_ring}")
        gpu = _spread(everything, on_gpu)
        rest = [i for i in everything if i not in gpu]
        # One slot stays free for the layers that only pass through at the first step, a ring if some always do.
        spare = 1 if len(rest) < cfg.ram_layers else cfg.ram_ring
        if cfg.ram_layers < spare:
            raise ValueError(f"offload.ram_layers ({cfg.ram_layers}) must hold the ring of {spare}")
        host = _spread(rest, min(len(rest), cfg.ram_layers - spare)) if rest else set()
        self._num_host = min(cfg.ram_layers, len(host) + spare)
        for i in gpu | host:
            self.layers[i].home = "gpu" if i in gpu else "host"

    # The threads

    def _guard(self, work) -> None:
        try:
            torch.cuda.set_device(self.device)
            work()
        except BaseException as error:  # noqa: BLE001 - handed to the model's thread
            if self._error is None and not self._closed.is_set():
                self._error = error

    def _get(self, source: queue.Queue):
        while True:
            try:
                return source.get(timeout=0.5)
            except queue.Empty:
                self._check()

    def _check(self) -> None:
        if self._error is not None:
            raise RuntimeError("streaming the experts failed") from self._error
        if self._closed.is_set():
            raise RuntimeError("the expert streamer is closed")

    def _pin(self) -> None:
        """Page-locking takes about as long as the first reads: hand the slots out one by one."""
        for _ in range(self._num_host):
            if self._closed.is_set():
                return
            slot = _HostSlot(self.size)
            self._host_slots.append(slot)
            self._free_host.put(slot)

    def _read_layers(self) -> None:
        stream = torch.cuda.Stream(self.device)
        disk = [i for i, layer in enumerate(self.layers) if layer.home == "disk"]
        for i in itertools.chain(range(len(self.layers)), itertools.cycle(disk)):
            layer, slot = self.layers[i], self._get(self._free_host)
            if slot.copied is not None:
                slot.copied.synchronize()
            self._read(layer.extent, slot)
            if layer.home != "gpu":
                layer.host.put(slot)
                continue
            own = self._own[i]
            self._copy(stream, layer.extent, slot, own)
            self._free_host.put(slot)
            layer.gpu.set_result(own)

    def _read(self, extent: _Extent, slot: _HostSlot) -> None:
        began, view = time.perf_counter(), memoryview(slot.map)
        file = os.open(extent.path, os.O_RDONLY | (os.O_DIRECT if self.config.direct_io else 0))
        end = min(extent.size, os.fstat(file).st_size - extent.start)

        def read(at: int) -> None:
            stop = min(at + _CHUNK, extent.size)
            while at < min(stop, end):
                self._check()
                got = os.preadv(file, [view[at:stop]], extent.start + at)
                if got <= 0:
                    raise OSError(f"short read of {extent.path}")
                at += got

        try:
            list(self._io.map(read, range(0, extent.size, _CHUNK)))
        finally:
            os.close(file)
        self.read_bytes += end
        self.read_seconds += time.perf_counter() - began

    def _copy(self, stream: torch.cuda.Stream, extent: _Extent, source: _HostSlot, target: _GpuSlot) -> None:
        with torch.cuda.stream(stream):
            if target.released is not None:
                stream.wait_event(target.released)
            target.bytes[: extent.size].copy_(source.bytes[: extent.size], non_blocking=True)
            target.ready = source.copied = stream.record_event()

    def _copy_layers(self, ring: list[int]) -> None:
        stream = torch.cuda.Stream(self.device)
        for i in itertools.cycle(ring):
            layer = self.layers[i]
            target, source = self._get(self._free_gpu), self._get(layer.host)
            self._copy(stream, layer.extent, source, target)
            (layer.host if layer.home == "host" else self._free_host).put(source)
            self._ready.put((i, target))

    # The model's thread

    def experts(self, index: int, num_heads: int) -> Iterator[tuple[Int4Weight, Int4Weight]]:
        """The (gate / up, down) weights of every head of MoE layer ``index``; they are valid until the iteration
        ends, on the current stream."""
        if index != self._next:
            raise RuntimeError(f"MoE layer {index} asked for its experts, {self._next} is next")
        self._next = (index + 1) % len(self.layers)
        layer, stream = self.layers[index], torch.cuda.current_stream()
        began, slot = self._mark(stream), None
        if layer.home == "gpu":
            while not layer.gpu.done():
                self._check()
                time.sleep(1e-3)
            slot = layer.gpu.result()
        else:
            _, slot = self._get(self._ready)
        stream.wait_event(slot.ready)
        self._waits.append((began, self._mark(stream)))
        try:
            parts = {}
            for part, name in self.names[index].items():
                at, dtype, shape = layer.extent.tensors[name]
                count = shape[0] * shape[1] * shape[2] * dtype.itemsize
                parts[part] = slot.bytes[at : at + count].view(dtype).view(shape)
            for h in range(num_heads):
                yield tuple(Int4Weight(*(parts[f"{w}_{p}"][h] for p in "qsz")) for w in ("w13", "w2"))
        finally:
            if layer.home != "gpu":
                slot.released = stream.record_event()
                self._free_gpu.put(slot)

    def _mark(self, stream: torch.cuda.Stream) -> torch.cuda.Event:
        event = torch.cuda.Event(enable_timing=True)
        event.record(stream)
        return event

    def report(self) -> str:
        """How long the GPU has waited for weights at each step since the last report, and what to tune the slots by."""
        torch.cuda.synchronize(self.device)
        waits = [a.elapsed_time(b) / 1e3 for a, b in self._waits]
        self._waits, n = [], len(self.layers)
        steps = [sum(waits[i : i + n]) for i in range(0, len(waits), n)]
        speed = self.read_bytes / max(self.read_seconds, 1e-9) / 1e9
        text = f"waited for experts {', '.join(f'{s:.2f}' for s in steps)} s per step"
        text += f"; read {self.read_bytes / 1e9:.0f} GB from disk at {speed:.2f} GB/s"
        text += f"; peak GPU memory {torch.cuda.max_memory_allocated(self.device) / 1e9:.1f} GB"
        self.read_bytes, self.read_seconds = 0, 0.0
        return text

    def close(self) -> None:
        self._closed.set()
        for thread in self._threads:
            thread.join()
        self._io.shutdown()
        torch.cuda.synchronize(self.device)
        for slot in self._host_slots:
            slot.close()
