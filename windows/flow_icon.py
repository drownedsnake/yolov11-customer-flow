"""Build-time icon resources for Flow26. No SDK or third-party package required."""
import ctypes
from ctypes import wintypes
from struct import pack, unpack_from

RT_ICON, RT_GROUP_ICON = 3, 14


def _icons(ico):
    reserved, kind, count = unpack_from("<HHH", ico)
    if reserved or kind != 1 or not 2 <= count <= 64:
        raise ValueError("Expected a multi-resolution Windows icon")
    images = {}
    group = bytearray(ico[:6])
    for i in range(count):
        start = 6 + 16*i
        width, height, _, _, _, _, size, offset = unpack_from("<BBBBHHII", ico, start)
        if (width != height or width in images or offset < 6 + 16*count
                or size < 16 or offset + size > len(ico)):
            raise ValueError("Invalid or duplicate icon frame")
        images[width] = ico[offset:offset+size]
        # A GRPICONDIRENTRY substitutes a 16-bit resource ID for the ICO file offset.
        group.extend(ico[start:start+12] + pack("<H", i+1))
    if not {0, 16, 32}.issubset(images):  # ICO stores 256 as zero.
        raise ValueError("Missing 16, 32 or 256 pixel icon")
    return images, bytes(group)


def _pe(exe):
    """Read the two PE data directories needed here without loading executable code."""
    header, = unpack_from("<I", exe, 0x3c)
    if exe[:2] != b"MZ" or exe[header:header+4] != b"PE\0\0":
        raise ValueError("Not a Windows executable")
    machine, count, _, _, _, length, _ = unpack_from("<HHIIIHH", exe, header+4)
    optional = header+24
    magic, = unpack_from("<H", exe, optional)
    if magic not in (0x10b, 0x20b):
        raise ValueError("Unexpected PE format")
    directories = optional + (112 if magic == 0x20b else 96)
    resources, = unpack_from("<I", exe, directories+8*2)
    signature = unpack_from("<II", exe, directories+8*4)
    sections = optional + length

    def file_offset(rva):
        for i in range(count):
            base, size, raw = unpack_from("<III", exe, sections+40*i+12)
            if base <= rva < base + size:
                return raw + rva - base
        raise ValueError("PE resource address outside file sections")

    return machine, signature, resources, file_offset


def verify_icon(exe, ico, label):
    """Require one icon group pointing to the exact original image at every size."""
    expected, _ = _icons(ico)
    _, _, rva, offset = _pe(exe)
    root = offset(rva)

    def entries(directory):
        named, numeric = unpack_from("<HH", exe, directory+12)
        for i in range(named+numeric):
            name, relative = unpack_from("<II", exe, directory+16+i*8)
            yield name, root + (relative & 0x7fffffff)

    icons = {}
    groups = []
    for kind, folder in entries(root):
        if kind not in (RT_ICON, RT_GROUP_ICON):
            continue
        for name, languages in entries(folder):
            for _, leaf in entries(languages):
                address, size = unpack_from("<II", exe, leaf)
                start = offset(address)
                data = exe[start:start+size]
                if kind == RT_ICON:
                    icons[name] = data
                else:
                    groups.append(data)
    if len(groups) != 1 or groups[0][:6] != ico[:6]:
        raise ValueError(f"{label}: expected exactly one complete Windows icon group")
    group = groups[0]
    found = {}
    for i in range(len(expected)):
        w, h, size, key = unpack_from("<BB6xIH", group, 6+i*14)
        if w != h or key not in icons or size != len(icons[key]):
            raise ValueError(f"{label}: invalid icon resource {key}")
        found[w] = icons[key]
    if found != expected:
        raise ValueError(f"{label}: embedded artwork differs from windows/Flow26.ico")
    print(label, "verified Windows icon sizes:", sorted(w or 256 for w in found), flush=True)


def embed_launcher(path, ico):
    """Called only on a temporary, verified release copy or a fresh launcher build."""
    exe = path.read_bytes()
    machine, signature, _, _ = _pe(exe)
    if (path.name != "Flow26.exe" or path.is_symlink() or machine != 0x8664
            or signature != (0, 0) or "python\\pythonw.exe".encode("utf-16le") not in exe):
        raise ValueError("Expected the unsigned x64 Flow26 launcher")
    images, group = _icons(ico)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    begin = kernel.BeginUpdateResourceW
    begin.argtypes = [wintypes.LPCWSTR, wintypes.BOOL]
    begin.restype = wintypes.HANDLE
    update = kernel.UpdateResourceW
    update.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p, wintypes.WORD,
                       ctypes.c_void_p, wintypes.DWORD]
    update.restype = wintypes.BOOL
    end = kernel.EndUpdateResourceW
    end.argtypes = [wintypes.HANDLE, wintypes.BOOL]
    end.restype = wintypes.BOOL
    handle = begin(str(path.resolve()), False)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        for i, image in enumerate(images.values(), 1):
            if not update(handle, RT_ICON, i, 0, image, len(image)):
                raise ctypes.WinError(ctypes.get_last_error())
        if not update(handle, RT_GROUP_ICON, 1, 0, group, len(group)):
            raise ctypes.WinError(ctypes.get_last_error())
    except BaseException:
        end(handle, True)
        raise
    if not end(handle, False):
        raise ctypes.WinError(ctypes.get_last_error())
    verify_icon(path.read_bytes(), ico, path.name)
