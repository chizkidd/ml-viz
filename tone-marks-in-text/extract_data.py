"""Measure what Unicode forms do to Igbo and Yoruba text: mixed encodings, token counts, and marks that do not survive.

Usage:
    python3 -m pip install tiktoken==0.14.0 tokenizers==0.23.3 sentencepiece==0.2.3
    curl -LO https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz && tar xzf flores200_dataset.tar.gz
    python3 tone-marks-in-text/extract_data.py flores200_dataset > tone-marks-in-text/data.json

Reads the 1,012 devtest sentences of FLORES-200 in English, Igbo and Yoruba (same sentences in each), plus the
clip transcripts already in igbo-tone-loss/data.json. Only counts and single words from FLORES are written out.
Tokenizer files are downloaded from their public repositories at the revisions pinned below.
"""
import collections
import json
import pathlib
import re
import sys
import unicodedata as U

import sentencepiece
import tiktoken
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

TONE, DOT = {0x300, 0x301, 0x304}, {0x323}
FORMS = {
    "nfc": lambda s: U.normalize("NFC", s),
    "nfd": lambda s: U.normalize("NFD", s),
    "notone": lambda s: drop(s, TONE),
    "none": lambda s: drop(s, TONE | DOT),
}
TOKENIZERS = [
    ("GPT-2", "tiktoken", "gpt2", None),
    ("GPT-4", "tiktoken", "cl100k_base", None),
    ("GPT-4o", "tiktoken", "o200k_base", None),
    ("Qwen2.5", "hf", "Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    ("XLM-R", "hf", "FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"),
    ("NLLB-200", "hf", "facebook/nllb-200-distilled-600M", "f8d333a098d19b4fd9a8b18f94170487ad3f821d"),
    ("mBERT cased", "hf", "google-bert/bert-base-multilingual-cased", "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"),
    ("mBERT uncased", "hf", "google-bert/bert-base-multilingual-uncased", "7cbf9a625e29989f6b9c6c2fa68234c304f7e38f"),
]
EXAMPLES = ["08", "06", "02", "18", "10", "21"]  # clips shown token by token


def drop(s, marks):
    return U.normalize("NFC", "".join(c for c in U.normalize("NFD", s) if ord(c) not in marks))


def marks(s):
    return sum(ord(c) in TONE | DOT for c in U.normalize("NFD", s))


def piece(b):
    """A token as text, or as hex bytes when it holds only part of a character."""
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return {"b": b.hex(" ")}


def byte_table():
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    t, n = {chr(b): b for b in keep}, 0
    for b in range(256):
        if b not in keep:
            t[chr(256 + n)] = b
            n += 1
    return t


class Tok:
    def __init__(self, kind, name, rev):
        self.kind = kind
        if kind == "tiktoken":
            self.e = tiktoken.get_encoding(name)
            return
        self.e = Tokenizer.from_pretrained(name, revision=rev)
        self.e.no_truncation()
        self.e.no_padding()
        self.unk = {self.e.token_to_id(u) for u in ("<unk>", "[UNK]")} - {None}
        self.bytes = byte_table() if name.startswith("Qwen") else None

    def run(self, s):
        """(number of tokens, number of unknown tokens, text the tokens stand for)"""
        if self.kind == "tiktoken":
            ids = self.e.encode(s, disallowed_special=())
            return len(ids), 0, self.e.decode(ids)
        ids = self.e.encode(s, add_special_tokens=False).ids
        return len(ids), sum(i in self.unk for i in ids), self.e.decode(ids)

    def pieces(self, s):
        if self.kind == "tiktoken":
            return [piece(self.e.decode_single_token_bytes(i)) for i in self.e.encode(s, disallowed_special=())]
        r = self.e.encode(s, add_special_tokens=False)
        if self.bytes:
            return [piece(bytes(self.bytes[c] for c in t)) for t in r.tokens]
        return [{"u": s[a:b]} if i in self.unk else t.replace("\u2581", " ") for i, t, (a, b) in zip(r.ids, r.tokens, r.offsets)]


def original(name, rev, lines):
    """The same count with the SentencePiece file the model was released with, to tell the model from the fast port."""
    m = sentencepiece.SentencePieceProcessor(model_file=hf_hub_download(name, "sentencepiece.bpe.model", revision=rev))
    out = {}
    for f in ("nfc", "nfd"):
        t = [FORMS[f](s) for s in lines]
        ids = [m.encode(s) for s in t]
        out[f] = {"tokens": sum(map(len, ids)), "marks": sum(map(marks, t)), "kept": sum(min(marks(s), marks(m.decode(i))) for s, i in zip(t, ids))}
    return out


def words(lines):
    return [w for s in lines for w in re.findall(r"[^\W\d_][\w\u0300-\u036f]*", s)]


def corpus(lines):
    ws = words(lines)
    forms = collections.defaultdict(collections.Counter)
    for w in ws:
        forms[U.normalize("NFC", w)][w] += 1
    split = {k: v for k, v in forms.items() if len(v) > 1}
    # a search typed the common way (NFC) finds only the copies stored that way
    rows = sorted(({"w": k, "found": v[k], "total": sum(v.values())} for k, v in split.items()), key=lambda r: (-r["total"], r["w"]))
    low = {U.normalize("NFC", w).lower() for w in ws}
    d = U.normalize("NFD", "".join(lines))
    return {
        "lines": len(lines),
        "not_nfc": sum(not U.is_normalized("NFC", s) for s in lines),
        "words": len(ws),
        "distinct": len(forms),
        "split_words": len(split),
        "split_uses": sum(r["total"] for r in rows),
        "missed_uses": sum(r["total"] - r["found"] for r in rows),
        "examples": rows[:8],
        "tone_marks": sum(ord(c) in TONE for c in d),
        "dots": sum(ord(c) in DOT for c in d),
        "vocab": {"all": len(low), "notone": len({drop(w, TONE) for w in low}), "none": len({drop(w, TONE | DOT) for w in low})},
    }


def main(root):
    root = pathlib.Path(root)
    read = lambda l: [s for s in (root / "devtest" / f"{l}_Latn.devtest").read_text(encoding="utf-8").split("\n") if s]
    text = {l: read(l) for l in ("eng", "ibo", "yor")}
    assert {len(v) for v in text.values()} == {1012}
    clips = json.loads((pathlib.Path(__file__).parent.parent / "igbo-tone-loss/data.json").read_text(encoding="utf-8"))["rows"]
    clips = [c for c in clips if c["lang"] in ("ibo_Latn", "yor_Latn")]
    toks = []
    for label, kind, name, rev in TOKENIZERS:
        t = Tok(kind, name, rev)
        row = {"name": label, "id": name, "english": sum(t.run(s)[0] for s in text["eng"])}
        for l in ("ibo", "yor"):
            row[l] = {}
            for f in FORMS:
                r = [(marks(FORMS[f](s)), *t.run(FORMS[f](s))) for s in text[l]]
                row[l][f] = {"tokens": sum(x[1] for x in r), "unknown": sum(x[2] for x in r), "marks": sum(x[0] for x in r), "kept": sum(min(x[0], marks(x[3])) for x in r)}
        if label in ("XLM-R", "NLLB-200"):
            row["original"] = {l: original(name, rev, text[l]) for l in ("ibo", "yor")}
        row["pieces"] = {c["clip_id"]: {f: t.pieces(FORMS[f](c["gt"])) for f in FORMS} for c in clips if c["clip_id"] in EXAMPLES}
        toks.append(row)
    out = {
        "source": "FLORES-200 devtest (eng, ibo, yor) and the clip transcripts of igbo-tone-loss",
        "corpus": {l: corpus(text[l]) for l in text},
        "tokenizers": toks,
        "clips": [{"id": c["clip_id"], "lang": c["lang"][:3], "text": FORMS["nfc"](c["gt"])} for c in clips],
        "examples": EXAMPLES,
    }
    json.dump(out, sys.stdout, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main(sys.argv[1])
