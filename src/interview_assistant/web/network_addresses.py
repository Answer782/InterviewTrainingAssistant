"""Read bounded Windows LAN address snapshots without choosing a listener.

The mobile transport remains the sole listener owner. Native WLAN identity,
rather than an address prefix or a localized adapter name, identifies connected
wireless interfaces. Call this synchronous reader outside the Qt owner loop.
"""

from __future__ import annotations

import ctypes
import ipaddress
import socket
import uuid
from dataclasses import dataclass
from sys import platform as _platform
from typing import TypeVar

_DWORD = ctypes.c_uint32
_POINTER = ctypes.c_void_p
_MAX_WLAN_INTERFACES = 64
_MAX_ADAPTER_BYTES = 1024 * 1024
_MAX_ADAPTERS = 256
_MAX_UNICAST_ADDRESSES = 1024
_ERROR_BUFFER_OVERFLOW = 111
_WLAN_CONNECTED = 1
_IF_TYPE_IEEE80211 = 71
_IF_TYPE_ETHERNET = 6
_IF_OPER_STATUS_UP = 1


class _DiscoveryError(ValueError):
    """A native snapshot was unavailable or exceeded its read bounds."""


class _WlanInterface(ctypes.Structure):
    _fields_ = [
        ("guid", ctypes.c_ubyte * 16),
        ("description", ctypes.c_uint16 * 256),
        ("state", _DWORD),
    ]


class _WlanListHeader(ctypes.Structure):
    _fields_ = [("count", _DWORD), ("index", _DWORD)]


class _AddressHeader(ctypes.Structure):
    _fields_ = [("length", _DWORD), ("index", _DWORD)]


class _AddressAlignment(ctypes.Union):
    _anonymous_ = ("header",)
    _fields_ = [("alignment", ctypes.c_uint64), ("header", _AddressHeader)]


class _SocketAddress(ctypes.Structure):
    _fields_ = [("address", _POINTER), ("length", ctypes.c_int32)]


class _UnicastAddress(ctypes.Structure):
    _anonymous_ = ("header",)
    _fields_ = [
        ("header", _AddressAlignment),
        ("next", _POINTER),
        ("socket", _SocketAddress),
    ]


class _AdapterAddress(ctypes.Structure):
    # Prefix of IP_ADAPTER_ADDRESSES through OperStatus. Later Windows SDK
    # additions do not change these offsets; never assume the full SDK size.
    _anonymous_ = ("header",)
    _fields_ = [
        ("header", _AddressAlignment),
        ("next", _POINTER),
        ("name", _POINTER),
        ("unicast", _POINTER),
        ("anycast", _POINTER),
        ("multicast", _POINTER),
        ("dns_servers", _POINTER),
        ("dns_suffix", _POINTER),
        ("description", _POINTER),
        ("friendly_name", _POINTER),
        ("physical_address", ctypes.c_ubyte * 8),
        ("physical_address_length", _DWORD),
        ("flags", _DWORD),
        ("mtu", _DWORD),
        ("if_type", _DWORD),
        ("oper_status", ctypes.c_int32),
    ]


class _AdapterAddressWithGateway(ctypes.Structure):
    _fields_ = [
        *_AdapterAddress._fields_,
        ("ipv6_if_index", _DWORD),
        ("zone_indices", _DWORD * 16),
        ("first_prefix", _POINTER),
        ("transmit_link_speed", ctypes.c_uint64),
        ("receive_link_speed", ctypes.c_uint64),
        ("first_wins_server", _POINTER),
        ("first_gateway", _POINTER),
    ]


@dataclass(frozen=True)
class _AdapterSnapshot:
    guid: uuid.UUID
    if_index: int
    if_type: int
    oper_status: int
    addresses: tuple[str, ...]


_AddressNode = TypeVar("_AddressNode", _AdapterAddress, _UnicastAddress)


def connected_wlan_ipv4_addresses() -> tuple[str, ...]:
    """Return connected WLAN IPv4s in deterministic interface/address order.

    Unsupported platforms and unavailable native APIs return no preference so
    the caller can keep its existing Ethernet/address fallback. This reader
    owns no cache, worker, listener, GUI state, or network configuration.
    """

    if _platform != "win32":
        return ()
    try:
        wlan, adapters_api = _load_apis()
        connected = _connected_wlan_guids(wlan)
        if not connected:
            return ()
        return _select_addresses(connected, _adapter_snapshots(adapters_api))
    except (OSError, _DiscoveryError):
        return ()


def phone_lan_ipv4_addresses() -> tuple[str, ...]:
    """Prefer connected Wi-Fi and include routed Ethernet as a phone fallback."""
    if _platform != "win32":
        return ()
    try:
        wlan, adapters_api = _load_apis()
        try:
            connected = _connected_wlan_guids(wlan)
        except (OSError, _DiscoveryError):
            connected = frozenset()
        adapters = _adapter_snapshots(adapters_api, include_ethernet=True)
    except (OSError, _DiscoveryError):
        return ()
    wireless = _select_addresses(connected, adapters)
    wired = _select_addresses(frozenset(), adapters, if_type=_IF_TYPE_ETHERNET)
    return tuple(dict.fromkeys((*wireless, *wired)))


def _load_apis() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    wlan = ctypes.WinDLL("wlanapi", use_last_error=True)
    adapters = ctypes.WinDLL("iphlpapi", use_last_error=True)
    wlan.WlanOpenHandle.argtypes = [_DWORD, _POINTER, ctypes.POINTER(_DWORD), ctypes.POINTER(_POINTER)]
    wlan.WlanOpenHandle.restype = _DWORD
    wlan.WlanEnumInterfaces.argtypes = [_POINTER, _POINTER, ctypes.POINTER(_POINTER)]
    wlan.WlanEnumInterfaces.restype = _DWORD
    wlan.WlanFreeMemory.argtypes = [_POINTER]
    wlan.WlanFreeMemory.restype = None
    wlan.WlanCloseHandle.argtypes = [_POINTER, _POINTER]
    wlan.WlanCloseHandle.restype = _DWORD
    adapters.GetAdaptersAddresses.argtypes = [
        _DWORD, _DWORD, _POINTER, _POINTER, ctypes.POINTER(_DWORD),
    ]
    adapters.GetAdaptersAddresses.restype = _DWORD
    return wlan, adapters


def _connected_wlan_guids(api: ctypes.CDLL) -> frozenset[uuid.UUID]:
    version = _DWORD()
    handle = _POINTER()
    if api.WlanOpenHandle(2, None, ctypes.byref(version), ctypes.byref(handle)) != 0:
        raise _DiscoveryError("wlan_open_unavailable")
    listing = _POINTER()
    try:
        if not handle.value:
            raise _DiscoveryError("wlan_handle_missing")
        status = api.WlanEnumInterfaces(handle, None, ctypes.byref(listing))
        if status != 0 or not listing.value:
            raise _DiscoveryError("wlan_interfaces_unavailable")
        header = _WlanListHeader.from_address(listing.value)
        if header.count > _MAX_WLAN_INTERFACES:
            raise _DiscoveryError("wlan_interface_limit")
        base = listing.value + ctypes.sizeof(_WlanListHeader)
        connected = set()
        for index in range(header.count):
            item = _WlanInterface.from_address(base + index * ctypes.sizeof(_WlanInterface))
            if item.state == _WLAN_CONNECTED:
                connected.add(uuid.UUID(bytes_le=bytes(item.guid)))
        return frozenset(connected)
    finally:
        # Even an enum failure may have supplied memory. Free that allocation
        # before releasing the original client handle, including parse errors.
        try:
            if listing.value:
                api.WlanFreeMemory(listing)
        finally:
            if handle.value:
                api.WlanCloseHandle(handle, None)


def _adapter_snapshots(api: ctypes.CDLL, *, include_ethernet: bool = False) -> tuple[_AdapterSnapshot, ...]:
    size = 15 * 1024
    # Three resize retries tolerate a concurrently changing adapter inventory;
    # neither the native size request nor repeated overflow can grow forever.
    for _attempt in range(4):
        if size <= 0 or size > _MAX_ADAPTER_BYTES:
            raise _DiscoveryError("adapter_buffer_limit")
        buffer = ctypes.create_string_buffer(size)
        required = _DWORD(size)
        flags = 0x02 | 0x04 | 0x08  # SKIP_ANYCAST/MULTICAST/DNS_SERVER
        if include_ethernet:
            flags |= 0x0080  # INCLUDE_GATEWAYS
        status = api.GetAdaptersAddresses(socket.AF_INET, flags, None, buffer, ctypes.byref(required))
        if status == _ERROR_BUFFER_OVERFLOW:
            size = int(required.value)
            continue
        if status != 0:
            raise _DiscoveryError("adapter_addresses_unavailable")
        return _read_adapter_buffer(buffer, include_ethernet=include_ethernet)
    raise _DiscoveryError("adapter_resize_limit")


def _read_adapter_buffer(
    buffer: ctypes.Array[ctypes.c_char], *, include_ethernet: bool = False,
) -> tuple[_AdapterSnapshot, ...]:
    base = ctypes.addressof(buffer)
    end = base + ctypes.sizeof(buffer)

    def checked(address: int, size: int) -> int:
        if size < 0 or address < base or address > end - size:
            raise _DiscoveryError("adapter_pointer_outside_buffer")
        return address

    def node(address: int, kind: type[_AddressNode]) -> _AddressNode:
        checked(address, ctypes.sizeof(kind))
        item = kind.from_address(address)
        if item.length < ctypes.sizeof(kind):
            raise _DiscoveryError("adapter_node_too_short")
        checked(address, item.length)
        return item

    def ipv4(entry: _UnicastAddress) -> str | None:
        sockaddr = int(entry.socket.address or 0)
        checked(sockaddr, entry.socket.length)
        if entry.socket.length >= 16:
            raw = ctypes.string_at(sockaddr, 16)
            if int.from_bytes(raw[:2], "little") == socket.AF_INET:
                return socket.inet_ntop(socket.AF_INET, raw[4:8])
        return None

    def has_ethernet_gateway(item: _AdapterAddress, address: int) -> bool:
        if item.if_type != _IF_TYPE_ETHERNET or item.length < ctypes.sizeof(_AdapterAddressWithGateway):
            return False
        gateway = _AdapterAddressWithGateway.from_address(address).first_gateway
        # Exclude host-only Ethernet adapters with no IPv4 router.
        return bool(gateway and ipv4(node(gateway, _UnicastAddress)) not in (None, "0.0.0.0"))

    def adapter_guid(address: int) -> uuid.UUID:
        checked(address, 1)
        raw = ctypes.string_at(address, min(256, end - address)).split(b"\0", 1)
        if len(raw) != 2:
            raise _DiscoveryError("adapter_name_unterminated")
        try:
            return uuid.UUID(raw[0].decode("ascii"))
        except (ValueError, UnicodeError) as exc:
            raise _DiscoveryError("adapter_name_not_guid") from exc

    snapshots = []
    seen_adapters: set[int] = set()
    seen_unicast: set[int] = set()
    address = base
    while address:
        if address in seen_adapters or len(seen_adapters) >= _MAX_ADAPTERS:
            raise _DiscoveryError("adapter_traversal_limit")
        seen_adapters.add(address)
        item = node(address, _AdapterAddress)
        if item.oper_status == _IF_OPER_STATUS_UP and (item.if_type == _IF_TYPE_IEEE80211
                or (include_ethernet and has_ethernet_gateway(item, address))):
            ips = []
            unicast = int(item.unicast or 0)
            while unicast:
                if unicast in seen_unicast or len(seen_unicast) >= _MAX_UNICAST_ADDRESSES:
                    raise _DiscoveryError("unicast_traversal_limit")
                seen_unicast.add(unicast)
                entry = node(unicast, _UnicastAddress)
                value = ipv4(entry)
                if value:
                    ips.append(value)
                unicast = int(entry.next or 0)
            snapshots.append(_AdapterSnapshot(
                adapter_guid(int(item.name or 0)), int(item.index),
                int(item.if_type), int(item.oper_status), tuple(ips),
            ))
        address = int(item.next or 0)
    return tuple(snapshots)


def _select_addresses(
    connected: frozenset[uuid.UUID], adapters: tuple[_AdapterSnapshot, ...], *,
    if_type: int = _IF_TYPE_IEEE80211,
) -> tuple[str, ...]:
    candidates: set[tuple[int, int, str]] = set()
    for adapter in adapters:
        if adapter.if_type != if_type or adapter.oper_status != _IF_OPER_STATUS_UP:
            continue
        if if_type == _IF_TYPE_IEEE80211 and adapter.guid not in connected:
            continue
        for value in adapter.addresses:
            try:
                address = ipaddress.IPv4Address(value)
            except ipaddress.AddressValueError:
                continue
            # Shared (100.64/10) and public WLAN ranges are usable. RFC1918 or
            # is_global classification cannot establish interface reachability.
            if (int(address) < 0x01000000 or address.is_loopback or address.is_link_local
                    or address.is_multicast or address.is_reserved
                    or int(address) == 0xFFFFFFFF):
                continue
            candidates.add((adapter.if_index, int(address), str(address)))
    # An address repeated on more than one interface is still one preference.
    return tuple(dict.fromkeys(value for _index, _number, value in sorted(candidates)))
