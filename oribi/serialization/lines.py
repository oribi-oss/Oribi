"""Display-only line handling. SQL and structured exports keep their original data."""

import re
from typing import Any

# Match the boundaries recognized by str.splitlines(), including those which
# JSON permits as literal characters. Don't rewrite ordinary horizontal space.
_BREAKS = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
_HAS_BREAK = re.compile(f"[{_BREAKS}]")
# A literal backslash followed by 'n' must remain distinct from an actual LF.
_ESCAPES = str.maketrans({char: ascii(char)[1:-1] for char in _BREAKS + "\\"})
_JSON_ESCAPES = str.maketrans({char: f"\\u{ord(char):04x}" for char in _BREAKS})


def one_line(value: Any) -> str:
    """Collapse wrapped prose without reflowing spacing within a label."""
    text = str(value)
    if not _HAS_BREAK.search(text):
        return text
    return " ".join(part for line in text.splitlines() if (part := line.strip()))


def sample_text(value: Any) -> str:
    """Make each line break visible, including in multiline array displays."""
    return str(value).translate(_ESCAPES)


def category_text(label: str) -> str:
    """Keep quoted category values valid JSON, including U+0085, U+2028 and U+2029."""
    return label.translate(_JSON_ESCAPES)
