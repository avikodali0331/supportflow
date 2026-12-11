"""Uploaded photos, made safe and small enough to keep in the database.

Every photo is decoded and saved again as a JPEG at most MAX_SIDE pixels on its longest side. That keeps
each one to a few hundred KB, drops the camera's metadata (including GPS location), and means what we
later serve is a plain image we made, not the bytes someone uploaded.
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_SIDE = 1600                     # pixels on the longest side
QUALITY = 82                        # JPEG quality: small files, no visible loss at this size
Image.MAX_IMAGE_PIXELS = 50_000_000 # refuse "decompression bombs" (tiny files that expand to huge images)


@dataclass(frozen=True)
class Shrunk:
    data: bytes
    width: int
    height: int


def shrink(raw: bytes) -> Shrunk | None:
    """A JPEG copy of the photo, or None when it can't be read (HEIC, a damaged file, not an image)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as img:
                img.draft("RGB", (MAX_SIDE, MAX_SIDE))      # JPEGs decode straight at a smaller size
                img = ImageOps.exif_transpose(img)           # phone photos: turn them the right way up
                img.thumbnail((MAX_SIDE, MAX_SIDE))
                if img.mode in ("RGBA", "LA", "P"):
                    img = img.convert("RGBA")
                    flat = Image.new("RGB", img.size, "white")   # transparent parts become white, not black
                    flat.paste(img, mask=img.getchannel("A"))
                    img = flat
                elif img.mode != "RGB":
                    img = img.convert("RGB")
                out = io.BytesIO()
                img.save(out, "JPEG", quality=QUALITY, optimize=True)
                return Shrunk(out.getvalue(), img.width, img.height)
    except (UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning, OSError,
            ValueError, SyntaxError):
        return None
