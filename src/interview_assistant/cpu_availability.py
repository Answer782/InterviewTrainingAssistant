"""Report the logical CPUs available to a local worker."""

import os
import sys


def available_logical_cpus() -> int:
    cores = os.cpu_count() or 1
    if sys.platform != "win32" or cores == 1:
        return cores

    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    mask_pointer = ctypes.POINTER(ctypes.c_size_t)
    kernel.GetProcessAffinityMask.argtypes = (wintypes.HANDLE, mask_pointer, mask_pointer)
    kernel.GetProcessAffinityMask.restype = wintypes.BOOL
    process_mask = ctypes.c_size_t()
    system_mask = ctypes.c_size_t()
    if kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(process_mask),
                                     ctypes.byref(system_mask)) and process_mask.value:
        return process_mask.value.bit_count()
    return cores
