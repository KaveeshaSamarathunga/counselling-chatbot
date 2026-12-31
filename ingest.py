"""Read kb/*.md and kb/*.pdf, clean, chunk, embed with Ollama and store in Chroma."""
import csv
import re
import chromadb
import ollama
from pypdf import PdfReader
import config

BATCH = 32            # chunks embedded at a time, so large handbooks do not overload Ollama
MIN_PAGE_WORDS = 15   # skips blank pages, covers and picture-only pages


def clean(text):
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # rejoin words split across lines
    return re.sub(r"\s+", " ", text).strip()


def read_markdown(path):
    """Return the 'key: value' header and the body as one section."""
    header, body = path.read_text(encoding="utf-8").split("---", 1)
    meta = dict(line.split(":", 1) for line in header.strip().splitlines())
    return [({k.strip(): v.strip() for k, v in meta.items()}, clean(body))]


def pdf_details():
    """Optional kb/pdf_info.csv with columns file,title,source gives PDFs better names."""
    path = config.KB_DIR / "pdf_info.csv"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig") as f:
        return {row["file"].strip(): row for row in csv.DictReader(f)}


def read_pdf(path, details):
    """Return one section per page, so every answer can name the page it came from."""
    info = details.get(path.name, {})
    title = (info.get("title") or path.stem.replace("_", " ").replace("-", " ")).strip()
    source = (info.get("source") or path.name).strip()
    sections = []
    for number, page in enumerate(PdfReader(path).pages, 1):
        text = clean(page.extract_text() or "")
        if len(text.split()) >= MIN_PAGE_WORDS:
            sections.append(({"title": title, "type": "institutional",
                              "source": f"{source}, PDF page {number}", "page": number}, text))
    return sections


def chunk(text):
    words, step = text.split(), config.CHUNK_WORDS - config.CHUNK_OVERLAP
    pieces = []
    for start in range(0, len(words), step):
        pieces.append(" ".join(words[start:start + config.CHUNK_WORDS]))
        if start + config.CHUNK_WORDS >= len(words):
            break
    return pieces


def main():
    ids, texts, metas, details = [], [], [], pdf_details()
    for path in sorted(p for p in config.KB_DIR.iterdir() if p.suffix.lower() in (".md", ".pdf")):
        is_pdf = path.suffix.lower() == ".pdf"
        sections = read_pdf(path, details) if is_pdf else read_markdown(path)
        if not sections:
            print(f"SKIPPED  {path.name}: no readable text. It is probably a scan and needs OCR first")
            continue
        if any("[REPLACE" in text or "[REPLACE" in str(meta) for meta, text in sections):
            print(f"SKIPPED  {path.name}: still contains [REPLACE ...] placeholders")
            continue
        count = 0
        for meta, body in sections:
            for piece in chunk(body):
                ids.append(f"{path.name}-{count}")
                texts.append(piece)
                metas.append({**meta, "file": path.name, "chunk": count})
                count += 1
        pages = f"{len(sections)} page(s), " if is_pdf else ""
        print(f"LOADED   {path.name}: {pages}{count} chunk(s), type={sections[0][0]['type']}")

    client = chromadb.PersistentClient(path=str(config.INDEX_DIR))
    if "guidance" in [c.name for c in client.list_collections()]:
        client.delete_collection("guidance")
    store = client.create_collection("guidance", metadata={"hnsw:space": "cosine"})
    for i in range(0, len(ids), BATCH):
        part = slice(i, i + BATCH)
        # nomic-embed-text expects these task prefixes on documents and queries.
        vectors = ollama.embed(model=config.EMBED_MODEL, input=[
            f"search_document: {m['title']}. {t}" for m, t in zip(metas[part], texts[part])])["embeddings"]
        store.add(ids=ids[part], documents=texts[part], metadatas=metas[part],
                  embeddings=[list(v) for v in vectors])
        print(f"Embedded {min(i + BATCH, len(ids))} of {len(ids)}", end="\r")
    print(f"\nIndex built: {store.count()} chunks, {len(vectors[0])} dimensions each")
    print("Example chunk:", ids[0], "->", texts[0][:140], "...")


if __name__ == "__main__":
    main()
