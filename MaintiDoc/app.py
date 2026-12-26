import io
import logging
from pathlib import Path

import pymupdf
import streamlit as st
from PIL import Image, ImageOps
from maintidoc import db
from maintidoc.agent import ask
from maintidoc.extract import render
from maintidoc.ingest import ingest

st.set_page_config(page_title="MaintiDoc · Assistant documentaire", page_icon="📖", layout="wide")
st.title("MaintiDoc")
st.caption("Assistant documentaire de maintenance · Partie I")
logger = logging.getLogger("maintidoc")
kinds = {"table": "Tableau", "image": "Illustration", "text": "Texte"}


def checked_photo(upload):
    if upload is None:
        return None
    if upload.size > 12 * 1024**2:
        raise ValueError("Photo limitée à 12 Mo.")
    with Image.open(upload) as im:
        if im.width * im.height > 24_000_000:
            raise ValueError("Photo limitée à 24 mégapixels.")
        image = ImageOps.exif_transpose(im).convert("RGB")
        image.thumbnail((1400, 1400))
        result = io.BytesIO()
        image.save(result, "JPEG", quality=88)
        return result.getvalue()


with st.sidebar:
    st.header("Corpus")
    upload = st.file_uploader("Ajouter un PDF", type="pdf")
    if st.button("Indexer le PDF", disabled=not upload):
        try:
            with st.status("Indexation du document") as status:
                key = ingest(upload.getvalue(), upload.name, status.write)
            st.session_state["document"] = key
            st.success("Document indexé.")
        except Exception:
            logger.exception("Échec de l’indexation")
            st.error("Indexation interrompue. Vérifiez le PDF, les modèles et les journaux du service.")
    try:
        docs = {r["id"]: r for r in db.documents()}
    except Exception:
        st.error("PostgreSQL est indisponible. Vérifiez le service db.")
        st.stop()
    if not docs:
        st.info("Chargez un document pour commencer.")
        st.stop()
    doc = st.selectbox("Document actif", docs, key="document",
                       format_func=lambda k: docs[k]["filename"] + " · " + k[:8])
    pdf_data = db.document_pdf(doc)
    st.download_button("Ouvrir le PDF original", pdf_data, file_name=Path(docs[doc]["filename"]).name,
                       mime="application/pdf")
    if not docs[doc]["ready"]:
        st.warning("Le corpus initial est chargé. Les embeddings neuronaux restent à calculer.")
        if st.button("Compléter l’index multimodal"):
            try:
                with st.status("Indexation") as status:
                    ingest(pdf_data, docs[doc]["filename"], status.write)
                st.rerun()
            except Exception:
                logger.exception("Échec de l’enrichissement")
                st.error("Vérifiez Ollama et les modèles téléchargés.")
        st.stop()
    st.caption("Les recherches portent sur le document actif.")

st.subheader("Interroger le document")
st.write(docs[doc]["filename"])
turns = st.session_state.setdefault("turns_" + doc, [])
with st.form("question_" + doc):
    question = st.text_area("Votre question", placeholder="Quelle différence montre la figure 2 entre les deux formes d’attention ?",
                            max_chars=1400)
    photo = st.file_uploader("Photo à comparer aux illustrations (facultatif)", type=["jpg", "jpeg", "png"])
    submitted = st.form_submit_button("Rechercher", type="primary")
if submitted and not question.strip():
    st.info("Saisissez une question sur le document.")
if submitted and question.strip():
    try:
        with st.spinner("Recherche des preuves dans le PDF…"):
            history = [{"question": t[0], "réponse": " ".join(c["answer"] for c in t[1])[:650]}
                       for t in turns[-3:]]
            claims, clarification, trace = ask(doc, question.strip(), history, checked_photo(photo))
            turns.append((question, claims, clarification, trace))
    except Exception:
        logger.exception("Échec de la recherche")
        st.error("Recherche interrompue. Vérifiez les services, les modèles et le format de la photo.")

for number, (q, claims, clarification, trace) in enumerate(reversed(turns)):
    st.divider()
    st.subheader(q)
    if not claims:
        st.info("Preuves insuffisantes. " + clarification)
    reference_ids = list(dict.fromkeys(c["source"] for c in claims))
    for claim in claims:
        st.write(f"{claim['answer']} [{reference_ids.index(claim['source']) + 1}]")
    for idx, key in enumerate(reference_ids, 1):
        source = db.evidence(doc, key)
        page = source["page"]
        with st.expander(f"[{idx}] {docs[doc]['filename']} · p. {page} · {kinds[source['kind']]} · {key}"):
            for claim in claims:
                if claim["source"] == key:
                    st.text("« " + claim["quote"] + " »")
            if source["description"]:
                st.caption("Description générée par le modèle visuel")
                st.write(source["description"])
            st.caption("Extrait original")
            st.text(source["body"])
            if source["preview"]:
                st.image(bytes(source["preview"]))
            if st.checkbox(f"Voir la page {page}", key=f"{doc}-{len(turns)-number}-{key}"):
                with pymupdf.open(stream=pdf_data, filetype="pdf") as original:
                    p = original[page - 1]
                    st.image(render(p, p.rect))
    with st.expander("Recherches effectuées"):
        st.table(trace)
