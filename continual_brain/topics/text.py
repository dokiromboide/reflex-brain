"""Text helpers shared by the topic builder and the runtime index (stdlib only)."""
from __future__ import annotations

import re
import unicodedata

STOPWORDS = set("""
a al algo algun alguna algunas alguno algunos ante antes aqui asi aun cada casi como con contra cual cuales
cuando de del desde donde dos el ella ellas ello ellos en entre era eran es esa esas ese eso esos esta estaba
estado estan estar estas este esto estos fue fueron ha hace hacer han hasta hay la las le les lo los mas me mi
mis mucho muy nada ni no nos nuestra nuestro o otra otras otro otros para pero poco por porque que quien se sea
segun ser si sin sobre solo son su sus tambien tan tanto te tiene tienen todo todos toda todas tu un una uno
unos usar uso ya yo debe deben puede pueden siempre nunca cosa cosas tema temas todo lo trae traeme dame dime
sobre acerca info informacion datos guardado guardados guardadas guardada tenemos hay completo completa
completos completas resumir sin omitir lista listado
the a an and or of to in on for with by from at is are was were be been it its this that these those as not
no yes if then else into via per can should must will would use using used new
true false none null key value source type label content id properties description descripcion nota notas
""".split())


def norm(text: str) -> str:
    """Lowercase, strip accents, keep [a-z0-9] runs separated by single spaces."""
    text = unicodedata.normalize("NFD", str(text or "").lower())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def tokens(text: str, min_len: int = 3) -> list[str]:
    out = []
    for tok in norm(text).split():
        if len(tok) < min_len or tok in STOPWORDS or tok.isdigit():
            continue
        out.append(tok)
    return out


def stem(tok: str) -> str:
    """Very small Spanish/English plural folding: 'errores'->'error', 'personajes'->'personaje'."""
    for suffix in ("es", "s"):
        if len(tok) > 4 and tok.endswith(suffix):
            base = tok[: -len(suffix)]
            if suffix == "es" and base.endswith(("r", "l", "n", "d", "z")):
                return base
            if suffix == "s":
                return base
    return tok


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE = re.compile(r"\+?\d[\d\s().-]{7,}\d")


def scrub(text: str) -> str:
    """Remove e-mail addresses and phone-like numbers before text leaves the machine."""
    return _PHONE.sub("[num]", _EMAIL.sub("[email]", str(text or "")))
