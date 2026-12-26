"""Contrôle déterministe des identifiants et des citations verbatim."""
import re
import unicodedata

from pydantic import BaseModel, Field


class Claim(BaseModel):
    answer: str = Field(description="Une seule affirmation, en français")
    source: str = Field(description="Identifiant exact d'une preuve proposée")
    quote: str = Field(description="Court extrait littéral de la preuve, dans sa langue d'origine")


class Answer(BaseModel):
    claims: list[Claim]
    clarification: str = Field(description="Question ciblée si les preuves manquent, sinon chaîne vide")


def normalized(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip().casefold()


def verified(claims, sources):
    result = []
    for claim in claims[:8]:
        source = sources.get(claim.source)
        if not source or not claim.answer.strip():
            continue
        quote = normalized(claim.quote)
        if len(quote) < 5:
            continue
        if any(quote in normalized(s) for s in (source["body"], source.get("description") or "")):
            result.append(claim.model_dump())
    return result
