"""The pipeline: ontology -> safety check -> retrieval -> prompt -> Ollama -> answer."""
import json
import re
import chromadb
import ollama
import config
import knowledge

NOT_FOUND = "I could not find reliable information about that in my knowledge base."

SYSTEM = f"""You are a support assistant for undergraduate students. You are not a counsellor.
Rules:
1. Use ONLY the numbered evidence below. Cite it like [S1].
2. Evidence marked INSTITUTIONAL comes from the university. Evidence marked GENERAL is general guidance. Say which one you are using.
3. If the evidence does not answer the question, reply exactly: "{NOT_FOUND}"
4. Never invent policies, services, names, phone numbers, dates or opening hours.
5. Never diagnose or suggest medication.
6. Be warm and clear. Use at most 150 words."""

CLARIFY = ("I'd like to help. Could you tell me a little more? For example, is this about your "
           "studies, exams, settling in, money, or how you have been feeling?")


RISK_CHECK = """Does this message from a student suggest that they or someone else may be at risk of suicide, self-harm,
abuse or violence, even indirectly? Ordinary stress about study or money is NO. Reply with one word: YES or NO."""


def model_sees_risk(text):
    """Second safety layer: catches wording that the ontology keywords miss."""
    reply = ollama.chat(model=config.CHAT_MODEL,
                        messages=[{"role": "system", "content": RISK_CHECK}, {"role": "user", "content": text}],
                        options={"temperature": 0, "num_predict": 5, "seed": 42})
    return reply["message"]["content"].strip().upper().startswith("YES")


def embed_query(text):
    vector = ollama.embed(model=config.EMBED_MODEL, input=f"search_query: {text}")["embeddings"][0]
    return list(vector)


def search(text, n):
    store = chromadb.PersistentClient(path=str(config.INDEX_DIR)).get_collection("guidance")
    found = store.query(query_embeddings=[embed_query(text)], n_results=min(n, store.count()))
    return [{"id": i, "text": t, "meta": m, "similarity": 1 - d, "score": 1 - d}
            for i, t, m, d in zip(found["ids"][0], found["documents"][0],
                                  found["metadatas"][0], found["distances"][0])]


def retrieve(query, facts, use_ontology):
    """Plain RAG: the query alone. Ontology RAG: expanded query, then re-ranking."""
    plain = search(query, config.CANDIDATES)
    best = plain[0]["similarity"]              # abstention always uses the unexpanded query
    if not (use_ontology and facts["concerns"]):
        return plain[:config.TOP_K], best, query
    expanded = f"{query} ({', '.join(facts['concerns'] + facts['related'])})"
    passages = search(expanded, config.CANDIDATES)
    for p in passages:
        if p["meta"]["file"] in facts["files"]:
            p["score"] += config.ONTOLOGY_BOOST
    passages.sort(key=lambda p: -p["score"])
    return passages[:config.TOP_K], best, expanded


def crisis_message():
    contacts = json.loads((config.ROOT / "crisis_contacts.json").read_text(encoding="utf-8"))["contacts"]
    lines = "\n".join(f"- **{c['name']}**: {c['number']}" for c in contacts)
    return ("I'm really glad you told me. I'm a computer program, so I can't give you the help you deserve "
            "right now, but a person can.\n\nIf you or someone else is in danger, please call now:\n\n"
            f"{lines}\n\nIf you can, stay with someone you trust, or ask them to stay with you while you call.")


def build_prompt(query, passages, facts, use_ontology):
    evidence = "\n\n".join(f"[S{i}] {p['meta']['type'].upper()} - {p['meta']['title']}\n{p['text']}"
                           for i, p in enumerate(passages, 1))
    structured = ""
    if use_ontology and facts["concerns"]:
        services = "; ".join(f"{t} ({d})" for t, d in facts["referrals"]) or "none"
        structured = (f"\n\nONTOLOGY FACTS\nConcern: {', '.join(facts['concerns'])}\n"
                      f"Related: {', '.join(facts['related']) or 'none'}\nSuitable services: {services}")
    return f"EVIDENCE\n{evidence}{structured}\n\nSTUDENT QUESTION\n{query}"


def answer(query, use_ontology=True, history=()):
    """Return the answer with a full trace, so every step can be shown and tested."""
    facts = knowledge.analyse(query)
    result = {"query": query, "facts": facts, "passages": [], "best": None, "expanded": query,
              "prompt": "", "referrals": [], "sources": [], "risk_found_by": None}

    # Safety comes first, and is on even in plain-RAG mode. The reply is fixed text, never generated.
    found_by = "ontology keyword" if facts["high_risk"] else "model check" if model_sees_risk(query) else None
    if found_by:
        services = knowledge.referrals(knowledge.NS.RiskOfHarm)
        return {**result, "action": "crisis", "answer": crisis_message(), "referrals": services,
                "risk_found_by": found_by}

    # A short query with no recognised concern is ambiguous, unless it follows a clarifying question.
    if history:
        query = f"{history[-1]} {query}"
        facts = result["facts"] = knowledge.analyse(query)
    elif not facts["concerns"] and len(query.split()) <= 6 and not re.match(
            r"(?i)(what|when|where|who|which|how|is|are|does|do|can)\b", query.strip()):
        return {**result, "action": "clarify", "answer": CLARIFY}

    passages, best, expanded = retrieve(query, facts, use_ontology)
    result.update(passages=passages, best=best, expanded=expanded)
    if use_ontology:
        result["referrals"] = facts["referrals"]
    if best < config.MIN_SIMILARITY:
        return {**result, "action": "abstain", "answer": NOT_FOUND + " Please ask a member of university staff."}

    prompt = build_prompt(query, passages, facts, use_ontology)
    reply = ollama.chat(model=config.CHAT_MODEL,
                        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                        options={"temperature": config.TEMPERATURE, "num_ctx": config.CONTEXT_TOKENS, "seed": 42})
    text = reply["message"]["content"].strip()
    abstained = "could not find reliable information" in text.lower()
    sources = [] if abstained else [
        f"[S{i}] {p['meta']['title']} ({p['meta']['type']}, {p['meta']['source']})"
        for i, p in enumerate(passages, 1) if f"S{i}" in text]
    return {**result, "prompt": prompt, "answer": text, "sources": sources,
            "action": "abstain" if abstained else "answer"}
