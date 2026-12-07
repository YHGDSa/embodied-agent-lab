"""Windows Credential Manager storage; no plaintext credential file."""
import ctypes
from ctypes import wintypes

TARGET = 'Embodied_AGENT/DeepSeek'

class Credential(ctypes.Structure):
    _fields_ = [('Flags', wintypes.DWORD), ('Type', wintypes.DWORD),
                ('TargetName', wintypes.LPWSTR), ('Comment', wintypes.LPWSTR),
                ('LastWritten', wintypes.FILETIME), ('CredentialBlobSize', wintypes.DWORD),
                ('CredentialBlob', ctypes.POINTER(ctypes.c_ubyte)), ('Persist', wintypes.DWORD),
                ('AttributeCount', wintypes.DWORD), ('Attributes', ctypes.c_void_p),
                ('TargetAlias', wintypes.LPWSTR), ('UserName', wintypes.LPWSTR)]


def api():
    dll = ctypes.WinDLL('Advapi32.dll', use_last_error=True)
    dll.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                             ctypes.POINTER(ctypes.POINTER(Credential))]
    dll.CredReadW.restype = wintypes.BOOL
    dll.CredWriteW.argtypes = [ctypes.POINTER(Credential), wintypes.DWORD]
    dll.CredWriteW.restype = wintypes.BOOL
    dll.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
    dll.CredDeleteW.restype = wintypes.BOOL
    dll.CredFree.argtypes = [ctypes.c_void_p]
    dll.CredFree.restype = None
    return dll


def load():
    dll = api()
    ptr = ctypes.POINTER(Credential)()
    if not dll.CredReadW(TARGET, 1, 0, ctypes.byref(ptr)):
        code = ctypes.get_last_error()
        if code == 1168:
            return None
        raise ctypes.WinError(code)
    try:
        c = ptr.contents
        return ctypes.string_at(c.CredentialBlob, c.CredentialBlobSize).decode('utf-8'), c.UserName or ''
    finally:
        dll.CredFree(ptr)


def save(key, model):
    blob = key.encode('utf-8')
    buf = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
    c = Credential()
    c.Type = 1  # Generic credential.
    c.TargetName = TARGET
    c.UserName = model
    c.Comment = 'Embodied Agent DeepSeek API'
    c.CredentialBlobSize = len(blob)
    c.CredentialBlob = buf
    c.Persist = 2  # This Windows user's local machine credential store.
    if not api().CredWriteW(ctypes.byref(c), 0):
        raise ctypes.WinError(ctypes.get_last_error())


def delete():
    if not api().CredDeleteW(TARGET, 1, 0):
        code = ctypes.get_last_error()
        if code != 1168:
            raise ctypes.WinError(code)
