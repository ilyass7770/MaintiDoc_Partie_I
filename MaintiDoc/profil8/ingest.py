"""Lecteur LlamaIndex, puis indexation atomique par empreinte de document."""
from pathlib import Path
import sys

from llama_index.core import Document
from llama_index.core.readers.base import BaseReader
from llama_index.core.node_parser import SentenceSplitter

from . import db
from .extract import doc_id, extract
from .lexical import vector
from .models import describe, encode_text, encode_visual, language_encoder


class MaintenancePDFReader(BaseReader):
    def __init__(self):
        self.previews = {}

    def load_data(self, data, filename):
        documents = []
        self.previews.clear()
        for block in extract(data):
            documents.append(Document(
                id_=block.key, text=block.content,
                metadata={"source": filename, "page": block.page, "block": block.key,
                          "kind": block.kind, "bbox": list(block.box)},
            ))
            if block.image:
                self.previews[block.key] = block.image
        return documents


def ingest(data, filename, progress=lambda message: None):
    key = doc_id(data)
    with db.connection() as c:
        # Sérialise les doublons et libère automatiquement le verrou à la fin de la transaction.
        c.execute("SELECT pg_advisory_xact_lock(%s)", (int.from_bytes(bytes.fromhex(key[:16]), signed=True,
                                                                      byteorder="big"),))
        row = c.execute("SELECT ready FROM documents WHERE id=%s", (key,)).fetchone()
        if row and row["ready"]:
            return key
        c.execute("""INSERT INTO documents(id,filename,pdf) VALUES (%s,%s,%s)
                     ON CONFLICT DO NOTHING""", (key, Path(filename).name, data))
        progress("Extraction des pages et des tableaux")
        # Utiliser le tokenizer E5 local évite le téléchargement d'un tokenizer tiers.
        tokenizer = language_encoder().tokenizer
        splitter = SentenceSplitter(chunk_size=380, chunk_overlap=48,
                                    tokenizer=lambda s: tokenizer.encode(s, add_special_tokens=False),
                                    chunking_tokenizer_fn=lambda s: [s])
        language_encoder.cache_clear()
        pieces = []
        reader = MaintenancePDFReader()
        for doc in reader.load_data(data, filename):
            png = reader.previews.get(doc.id_)
            m = doc.metadata
            caption = visual = None
            if m["kind"] == "image":
                progress(f"Description du visuel · page {m['page']}")
                caption = describe(png)
                visual = db.literal(encode_visual(image=png))
                from .models import visual_encoder
                visual_encoder.cache_clear()
            c.execute("""
                INSERT INTO blocks(doc,id,page,kind,bbox,body,preview,lexical,description,visual)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s::vector,%s,%s::vector)
                ON CONFLICT (doc,id) DO UPDATE SET description=excluded.description,
                    visual=excluded.visual,body=excluded.body,bbox=excluded.bbox,
                    preview=excluded.preview,lexical=excluded.lexical
            """, (key, doc.id_, m["page"], m["kind"], m["bbox"], doc.text, png,
                  db.literal(vector(doc.text)), caption, visual))
            text = doc.text + ("\nDescription générée : " + caption if caption else "")
            for seq, part in enumerate(splitter.split_text(text)):
                pieces.append((doc.id_, seq, part))
        progress(f"Calcul des embeddings pour {len(pieces)} passages")
        for start in range(0, len(pieces), 32):
            batch = pieces[start:start+32]
            embeddings = encode_text([p[2] for p in batch])
            with c.cursor() as cursor:
                cursor.executemany("INSERT INTO passages VALUES (%s,%s,%s,%s,%s::vector)",
                                   [(key, *piece, db.literal(v)) for piece, v in zip(batch, embeddings, strict=True)])
        c.execute("UPDATE documents SET ready=true WHERE id=%s", (key,))
    return key


if __name__ == "__main__":
    path = Path(sys.argv[1])
    print(ingest(path.read_bytes(), path.name, lambda s: print(s, flush=True)))

