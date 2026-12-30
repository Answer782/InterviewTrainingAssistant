"""The desktop and phone use the very same offline TeX typesetter."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

_RENDERER_SHA256 = "ee5d16bd5fb79ab4634b91ea5a157f53e7a98c606c377991e7fb76375e6d7d5c"


@lru_cache(maxsize=1)
def renderer_bytes() -> bytes:
    payload = Path(__file__).with_name("tex_svg.js").read_bytes()
    if sha256(payload).hexdigest() != _RENDERER_SHA256:
        raise ValueError("公式排版资源校验失败")
    return payload
