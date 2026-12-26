"""Make outside text harmless inside the HTML report."""

import html
import json
import re

_HIDDEN = re.compile(
    "[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff\u061c\u200b\u200e\u200f\u2028-\u202e"
    "\u2060-\u2064\u2066-\u2069\ufeff\U000e0000-\U000e007f]"
)


def visible(text: str) -> str:
    """Show control, bidi override, invisible and unpaired surrogate characters as codes."""
    return _HIDDEN.sub(lambda m: f"⟨U+{ord(m[0]):04X}⟩", text.replace("\r\n", "\n"))


def esc(value: object) -> str:
    """Visible text that is safe in HTML content and in quoted attributes."""
    return html.escape(visible(str(value)), quote=True)


def script_json(data: object) -> str:
    """JSON that cannot end its script element or start markup."""
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for char in "<>&\u2028\u2029":
        text = text.replace(char, f"\\u{ord(char):04x}")
    return text
