"""URL standardization, prefix/target splitting and the character vocabulary.

The same functions run at training time and inside the API, so a URL is always
seen in exactly one form.
"""
from __future__ import annotations

import json
import string
from pathlib import Path

PAD, BOS, EOS = "<pad>", "<bos>", "<eos>"
SPECIALS = [PAD, BOS, EOS]
# Same character set as the authors' tokenizer; unknown characters map to "?".
DEFAULT_CHARS = (
    string.ascii_lowercase
    + string.ascii_uppercase
    + string.digits
    + ":/.?&=_-%+~#@!$,;()*[]{}|\\'`^\""
)


def standardize(url: str) -> str:
    """Lowercase scheme and host, force one "/" after the host, keep the rest as is.

    Path, query and fragment keep their case, digits and delimiters because those
    carry the lexical phishing signal. Strings without "://" (relative links) are
    only stripped of surrounding whitespace.
    """
    url = url.strip()
    i = url.find("://")
    if i == -1:
        return url
    scheme = url[:i].lower()
    rest = url[i + 3:]
    # authority ends at the first "/", "?" or "#"
    ends = [p for p in (rest.find("/"), rest.find("?"), rest.find("#")) if p != -1]
    j = min(ends) if ends else len(rest)
    authority, tail = rest[:j], rest[j:]
    if "@" in authority:  # keep userinfo as written, lowercase only the host part
        user, host = authority.rsplit("@", 1)
        authority = f"{user}@{host.lower()}"
    else:
        authority = authority.lower()
    if not tail.startswith("/"):
        tail = "/" + tail
    return f"{scheme}://{authority}{tail}"


def split_prefix_target(url: str) -> tuple[str, str]:
    """Split a URL into prefix (scheme + host + "/") and target (path, query, fragment)."""
    i = url.find("://")
    if i == -1:
        j = url.find("/")
        return (url, "") if j == -1 else (url[: j + 1], url[j + 1:])
    j = url.find("/", i + 3)
    if j == -1:
        return url + "/", ""
    return url[: j + 1], url[j + 1:]


class CharVocab:
    """Character vocabulary shared by the generator and the classifier."""

    def __init__(self, stoi: dict[str, int] | None = None):
        if stoi is None:
            stoi = {tok: i for i, tok in enumerate(SPECIALS)}
            for ch in DEFAULT_CHARS:
                stoi.setdefault(ch, len(stoi))
        self.stoi = dict(stoi)
        self.itos = {i: t for t, i in self.stoi.items()}
        self.unk_id = self.stoi["?"]

    pad_id = property(lambda self: self.stoi[PAD])
    bos_id = property(lambda self: self.stoi[BOS])
    eos_id = property(lambda self: self.stoi[EOS])

    def __len__(self) -> int:
        return max(self.stoi.values()) + 1

    def encode(self, text: str, max_len: int | None = None, bos: bool = False, eos: bool = False) -> list[int]:
        ids = [self.bos_id] if bos else []
        ids += [self.stoi.get(ch, self.unk_id) for ch in text]
        if eos:
            ids.append(self.eos_id)
        return ids[:max_len] if max_len is not None else ids

    def decode(self, ids) -> str:
        skip = {self.pad_id, self.bos_id, self.eos_id}
        out = []
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                break
            if i not in skip:
                out.append(self.itos.get(i, "?"))
        return "".join(out)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.stoi, ensure_ascii=False, indent=0))

    @classmethod
    def load(cls, path: str | Path) -> "CharVocab":
        return cls(json.loads(Path(path).read_text()))
