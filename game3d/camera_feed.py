"""Shows the tracker's camera picture inside the game window (picture-in-picture).

The tracker (perception.hand_sender --preview-to 127.0.0.1:5006) sends one small
mirrored JPEG per frame over local UDP. This module receives them in a thread
and copies the newest one into a Panda3D texture. Pillow only (installed with Ursina).
"""
from __future__ import annotations

import io
import socket
import threading
import time
from typing import Optional

DEFAULT_PREVIEW_PORT = 5006
DEFAULT_CONTROL_PORT = 5008


class CameraFeed:
    def __init__(self, port: int = DEFAULT_PREVIEW_PORT):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self.sock.bind(("127.0.0.1", port))
        self.sock.settimeout(0.2)
        self._jpg: Optional[bytes] = None
        self._new = False
        self._t = 0.0
        self._lock = threading.Lock()
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._run:
            try:
                data, _ = self.sock.recvfrom(65535)
            except (socket.timeout, OSError):
                continue
            with self._lock:
                self._jpg, self._new, self._t = data, True, time.perf_counter()

    def age(self) -> float:
        return time.perf_counter() - self._t if self._t else float("inf")

    def take(self):
        """Newest picture as a PIL RGB image, or None if nothing new arrived."""
        with self._lock:
            if not self._new or self._jpg is None:
                return None
            data, self._new = self._jpg, False
        from PIL import Image
        try:
            return Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:     # a broken datagram: skip it
            return None

    def close(self):
        self._run = False
        self.sock.close()


class FeedTexture:
    """A Panda3D texture we can refill every frame without creating new textures."""

    def __init__(self):
        from panda3d.core import Texture as PTexture
        self.PT = PTexture
        self.tex = PTexture("camera")
        self.size = None

    def update(self, img) -> None:
        from PIL import Image
        if img.size != self.size:
            self.size = img.size
            self.tex.setup2dTexture(img.size[0], img.size[1], self.PT.T_unsigned_byte, self.PT.F_rgb)
        r, g, b = img.transpose(Image.FLIP_TOP_BOTTOM).split()
        self.tex.setRamImage(Image.merge("RGB", (b, g, r)).tobytes())   # Panda stores BGR, bottom row first


def send_command(cmd: str, port: int = DEFAULT_CONTROL_PORT) -> None:
    """Tell the tracker something (e.g. 'recenter')."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.sendto(cmd.encode("ascii"), ("127.0.0.1", port))
        s.close()
    except OSError:
        pass
