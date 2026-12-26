"""Construit un amorçage SQL portable et vérifiable à partir du PDF fourni."""
import sys
from pathlib import Path

from .extract import doc_id, extract
from .lexical import vector


def quote(value):
    return "'" + value.replace("'", "''") + "'"


def main(source, target):
    data = source.read_bytes()
    doc = quote(doc_id(data))
    rows = extract(data)
    with target.open("w", encoding="utf8") as out:
        print("BEGIN;\nSET LOCAL standard_conforming_strings = on;", file=out)
        print(f"INSERT INTO documents(id,filename,pdf) VALUES ({doc},{quote(source.name)},"
              f"decode('{data.hex()}','hex')) ON CONFLICT DO NOTHING;", file=out)
        for b in rows:
            png = f"decode('{b.image.hex()}','hex')" if b.image else 'NULL'
            embedding = "[" + ",".join(format(x, ".8g") for x in vector(b.content)) + "]"
            print("INSERT INTO blocks(doc,id,page,kind,bbox,body,preview,lexical) VALUES ("
                  f"{doc},{quote(b.key)},{b.page},{quote(b.kind)},ARRAY{list(b.box)},"
                  f"{quote(b.content)},{png},{quote(embedding)}) ON CONFLICT DO NOTHING;", file=out)
        print("COMMIT;", file=out)
    from collections import Counter
    print(len(data), doc, Counter(b.kind for b in rows))


if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[1:]))
