import os
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row


@contextmanager
def connection():
    with psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row) as conn:
        yield conn


def documents():
    with connection() as c:
        return c.execute("SELECT id,filename,ready FROM documents ORDER BY filename,id").fetchall()


def evidence(doc, key):
    with connection() as c:
        return c.execute("SELECT * FROM blocks WHERE doc=%s AND id=%s", (doc, key)).fetchone()


def document_pdf(doc):
    with connection() as c:
        return bytes(c.execute("SELECT pdf FROM documents WHERE id=%s", (doc,)).fetchone()["pdf"])


def literal(vector):
    return "[" + ",".join(format(x, ".8g") for x in vector) + "]"


def search(doc, kind, query, english="", photo=None):
    """Fusion de rangs réciproques. Chaque canal classe les blocs du même PDF et type."""
    from .models import encode_text, encode_visual
    from .lexical import vector
    from collections import defaultdict

    scores = defaultdict(float)
    excerpts = {}
    with connection() as c:
        ranks = []
        passages = c.execute("""
            SELECT DISTINCT ON (b.id) b.id, p.body, p.embedding <=> %s::vector AS distance
            FROM blocks b JOIN passages p ON (p.doc,p.block)=(b.doc,b.id)
            WHERE b.doc=%s AND b.kind=%s ORDER BY b.id,distance
        """, (literal(encode_text([query], query=True)[0]), doc, kind)).fetchall()
        semantic = sorted(passages, key=lambda row: row["distance"])[:8]
        ranks.append(semantic)
        excerpts.update({row["id"]: row["body"] for row in semantic})
        lexical = c.execute("""
            SELECT id, body, lexical <=> %s::vector AS distance FROM blocks
            WHERE doc=%s AND kind=%s ORDER BY distance,id LIMIT 8
        """, (literal(vector(english or query)), doc, kind)).fetchall()
        ranks.append([r for r in lexical if r["distance"] < .9999])
        if kind == "image":
            for kwargs in ([{"image": photo}] if photo else []) + ([{"english": english}] if english else []):
                ranks.append(c.execute("""
                    SELECT id,body FROM blocks WHERE doc=%s AND kind='image' AND visual IS NOT NULL
                    ORDER BY visual <=> %s::vector,id LIMIT 8
                """, (doc, literal(encode_visual(**kwargs)))).fetchall())
        for ranking in ranks:
            for rank, row in enumerate(ranking, 1):
                scores[row["id"]] += 1 / (60 + rank)
        keys = sorted(scores, key=lambda k: (-scores[k], k))[:4]
        if not keys:
            return []
        rows = {r["id"]: r for r in c.execute("""
            SELECT id,page,kind,body,description FROM blocks WHERE doc=%s AND id=ANY(%s)
        """, (doc, keys)).fetchall()}
        for key in keys:
            rows[key]["passage"] = excerpts.get(key, rows[key]["body"])
        return [rows[key] for key in keys]
