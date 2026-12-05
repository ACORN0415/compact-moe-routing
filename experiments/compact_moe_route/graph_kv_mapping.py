"""Keep a staging graph's KV address stable across physical request arenas."""

from contextlib import contextmanager, ExitStack
from math import prod
from time import perf_counter

import torch


def _checked(result):
    code, *values = result
    if int(code) == 0:
        return values[0] if values else None
    if code.name == "CUDA_ERROR_OUT_OF_MEMORY":
        raise torch.OutOfMemoryError(code.name)
    raise RuntimeError(code.name)


class _CudaArray:
    def __init__(self, address, shape):
        self.__cuda_array_interface__ = {
            "shape": shape, "typestr": "<f2", "data": (int(address), False), "version": 2,
        }


class GraphKVMapping:
    """Own FP16 arenas with one additional, virtual-only, capture address."""

    def __init__(self, shape, requests, device=None):
        from cuda.bindings import driver

        self.driver = driver
        device = torch.cuda.current_device() if device is None else device
        torch.cuda.init()
        ordinal = _checked(driver.cuDeviceGet(device))
        supported = _checked(driver.cuDeviceGetAttribute(
            driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED, ordinal,
        ))
        if not supported:
            raise RuntimeError("This device does not support CUDA virtual address management")
        self.device = torch.device("cuda", device)
        self.shape = shape
        self.requests = requests
        prop = driver.CUmemAllocationProp()
        prop.type = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = device
        self.prop = prop
        access = driver.CUmemAccessDesc()
        access.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = device
        access.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        self.access = access
        self.bytes = 2 * prod(shape)
        granularity = _checked(driver.cuMemGetAllocationGranularity(
            prop, driver.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
        ))
        self.page_bytes = granularity
        self.mapped_bytes = ((self.bytes + granularity - 1) // granularity) * granularity
        self.physical_bytes = requests * self.mapped_bytes
        self._staging_mapped = False
        self._staging_tensor = None
        self.reset_timing()

    def reset_timing(self):
        self.map_seconds = 0.0
        self.unmap_seconds = 0.0
        self.wait_seconds = 0.0

    def _reserve(self, cleanup):
        addr = _checked(self.driver.cuMemAddressReserve(self.mapped_bytes, 0, 0, 0))
        cleanup.callback(lambda: _checked(self.driver.cuMemAddressFree(addr, self.mapped_bytes)))
        return addr

    def _map(self, address, handle):
        _checked(self.driver.cuMemMap(address, self.mapped_bytes, 0, handle, 0))
        try:
            _checked(self.driver.cuMemSetAccess(address, self.mapped_bytes, [self.access], 1))
        except Exception:
            self._unmap(address)
            raise

    def _unmap(self, addr):
        _checked(self.driver.cuMemUnmap(addr, self.mapped_bytes))

    def _tensor(self, address):
        view = torch.as_tensor(_CudaArray(address, self.shape), device=self.device)
        if view.data_ptr() != int(address):
            raise RuntimeError("The tensor must alias the CUDA mapping without copying")
        return view

    def __enter__(self):
        with torch.cuda.device(self.device), ExitStack() as acquiring:
            self._staging = self._reserve(acquiring)
            self._handles = []
            views = []
            for _ in range(self.requests):
                handle = _checked(self.driver.cuMemCreate(self.mapped_bytes, self.prop, 0))
                acquiring.callback(lambda handle=handle: _checked(self.driver.cuMemRelease(handle)))
                addr = self._reserve(acquiring)
                self._map(addr, handle)
                acquiring.callback(self._unmap, addr)
                self._handles.append(handle)
                views.append(self._tensor(addr))
            self.retained = tuple(views)
            self._cleanup = acquiring.pop_all()
        return self

    @contextmanager
    def staging(self, index, stream):
        if self._staging_mapped:
            raise RuntimeError("Wait for the current graph before mapping another arena")
        with torch.cuda.device(self.device):
            begin = perf_counter()
            self._map(self._staging, self._handles[index])
            self.map_seconds += perf_counter() - begin
            self._staging_mapped = True
            try:
                if self._staging_tensor is None:
                    self._staging_tensor = self._tensor(self._staging)
                yield self._staging_tensor
            finally:
                begin = perf_counter()
                try:
                    stream.synchronize()
                finally:
                    self.wait_seconds += perf_counter() - begin
                    begin = perf_counter()
                    self._unmap(self._staging)
                    self.unmap_seconds += perf_counter() - begin
                    self._staging_mapped = False

    def __exit__(self, *exc):
        with torch.cuda.device(self.device):
            try:
                torch.cuda.synchronize(self.device)
            finally:
                self._cleanup.close()
