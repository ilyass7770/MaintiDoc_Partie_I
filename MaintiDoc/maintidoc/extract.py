"""Extraction PDF locale. Les coordonnées sont exprimées en points PDF (origine en haut)."""
from dataclasses import dataclass
import hashlib
import re
import unicodedata

import pymupdf as pdf


@dataclass
class Block:
    page: int
    number: int
    kind: str
    box: tuple
    content: str
    image: bytes | None = None

    @property
    def key(self):
        return f"p{self.page}-{self.kind}-{self.number}"


def doc_id(data):
    return hashlib.sha256(data).hexdigest()


def clean(s):
    return unicodedata.normalize("NFKC", s).replace("\x00", "").strip()


def render(page, box):
    area = pdf.Rect(box) & page.rect
    scale = min(2, 1500 / max(area.width, area.height, 1))
    return page.get_pixmap(matrix=pdf.Matrix(scale, scale), clip=area, alpha=False).tobytes("png")


def tables(page, text_blocks):
    """Repérer aussi les tables à filets horizontaux avec légende, fréquentes en édition."""
    captions = [(pdf.Rect(b[:4]), clean(b[4])) for b in text_blocks
                if re.match(r"^(Table(?:au)?\s+\d+)[.:\s–-]", b[4], re.I)]
    found = []
    for rect, title in captions:
        # Garder uniquement une vraie légende, suivie d'un filet très proche.
        if not re.match(r"^Table(?:au)?\s+\d+\s*[:.\-–]", title, re.I):
            continue
        rules = sorted([d["rect"] for d in page.get_drawings()
                        if d["rect"].height < 2 and d["rect"].width > page.rect.width * .22
                        and d["rect"].y0 >= rect.y1 - 1], key=lambda r: r.y0)
        if not rules or rules[0].y0 - rect.y1 > 30:
            continue
        top = rules[0]
        same = [r for r in rules if abs(r.x0 - top.x0) < 4 and abs(r.x1 - top.x1) < 4]
        end = top
        for rule in same[1:]:
            if rule.y0 - end.y0 > 125 or any(
                b[1] > end.y0 and b[3] < rule.y0 and
                len(b[4].split()) > 28 and (b[0] < top.x0 - 4 or b[2] > top.x1 + 4)
                for b in text_blocks
            ):
                break
            end = rule
        if end.y0 - top.y0 > 16:
            box = pdf.Rect(top.x0 - 2, top.y0 - 2, top.x1 + 2, end.y0 + 2)
            found.append((box, title, ""))
    for tab in page.find_tables().tables:
        box = pdf.Rect(tab.bbox)
        if any((box & r).get_area() > box.get_area() * .65 for r, _, _ in found):
            continue
        near = [(abs(box.y0 - r.y1), title) for r, title in captions if abs(box.y0 - r.y1) < 38]
        title = min(near)[1] if near else "Tableau détecté"
        found.append((box, title, tab.to_markdown()))
    return found


def extract(data):
    if len(data) > 50 * 1024**2:
        raise ValueError("Le PDF dépasse 50 Mo.")
    result = []
    with pdf.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass or not 0 < len(doc) <= 250:
            raise ValueError("Choisissez un PDF déverrouillé de 1 à 250 pages.")
        for page in doc:
            text = [b for b in page.get_text("blocks", sort=True)
                    if b[6] == 0 and clean(b[4])]
            n = 0
            def add(kind, rect, content, image=None):
                nonlocal n
                n += 1
                result.append(Block(page.number + 1, n, kind, tuple(rect), clean(content), image))

            tab_regions = tables(page, text)
            for rect, title, grid in tab_regions:
                layout = page.get_text("text", clip=rect, sort=True)
                add("table", rect, title + "\n" + (grid or layout), render(page, rect))

            figures = [(pdf.Rect(b[:4]), clean(b[4])) for b in text
                       if re.match(r"^(Figure|Fig\.)\s*\d+", b[4], re.I)]
            boxes = []
            for im in page.get_image_info():
                r = pdf.Rect(im["bbox"]) & page.rect
                if r.width >= 18 and r.height >= 18 and r not in boxes:
                    boxes.append(r)
            for rect in boxes:
                near = [(max(0, cap.y0 - rect.y1), title) for cap, title in figures
                        if -5 <= cap.y0 - rect.y1 < 85 and cap.x0 < rect.x1 and cap.x1 > rect.x0]
                title = min(near)[1] if near else "Illustration du document"
                add("image", rect, title, render(page, rect))
            # Les schémas composés de tracés PDF peuvent ne contenir aucun bitmap.
            for cap, title in figures:
                if any(-5 <= cap.y0-r.y1 < 85 and r.x0 < cap.x1 and r.x1 > cap.x0 for r in boxes):
                    continue
                region = pdf.Rect(page.rect.x0, page.rect.y0, page.rect.x1, min(page.rect.y1, cap.y1 + 8))
                add("image", region, title + " (vue de la page jusqu’à la légende)", render(page, region))

            for b in text:
                r = pdf.Rect(b[:4])
                if any((r & box).get_area() > r.get_area() * .7 for box, _, _ in tab_regions):
                    continue
                if re.fullmatch(r"\d+", b[4].strip()):
                    continue
                add("text", r, b[4])
    if not result:
        raise ValueError("Aucun texte, tableau ou visuel exploitable.")
    return result
