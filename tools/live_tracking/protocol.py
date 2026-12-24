"""Binary-safe framing shared by the SSH client and the Linux worker."""
import json
import struct

HEADER = struct.Struct('!II')
MAX_JSON = 65536
MAX_IMAGE = 32 * 1024 * 1024


def send(stream, meta, image=b''):
    data = json.dumps(meta, allow_nan=False, separators=(',', ':')).encode()
    if len(data) > MAX_JSON or len(image) > MAX_IMAGE:
        raise ValueError('Message too large')
    stream.write(HEADER.pack(len(data), len(image)))
    stream.write(data)
    if len(image):
        stream.write(image)
    stream.flush()


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise EOFError('SSH 数据流中断')
    return data


def receive(stream):
    size, count = HEADER.unpack(read_exact(stream, HEADER.size))
    if not 0 < size <= MAX_JSON or count > MAX_IMAGE:
        raise ValueError('Invalid frame header')
    meta = json.loads(read_exact(stream, size))
    if not isinstance(meta, dict):
        raise ValueError('Invalid message')
    return meta, read_exact(stream, count)
