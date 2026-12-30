"""Read local attachments: digest for the cache key, base64 for the request."""

import base64
import hashlib
from pathlib import Path

from judgeleague.core.types import Attachment


def digest_attachment(attachment: Attachment) -> str:
    """Return the sha256 of a local attachment, checking the declared one."""
    try:
        with open(attachment.uri, "rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
    except OSError as error:
        raise ValueError(f"cannot read attachment {attachment.uri}: {error.strerror}") from error
    if attachment.sha256 and digest != attachment.sha256.lower():
        raise ValueError(f"attachment {attachment.uri} changed since it was recorded (sha256)")
    return digest


def encode_attachment(attachment: Attachment, digest: str) -> str:
    """Read a local attachment as base64; its content must still have this sha256."""
    try:
        data = Path(attachment.uri).read_bytes()
    except OSError as error:
        raise ValueError(f"cannot read attachment {attachment.uri}: {error.strerror}") from error
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"attachment {attachment.uri} changed while the request was waiting")
    return base64.b64encode(data).decode("ascii")
