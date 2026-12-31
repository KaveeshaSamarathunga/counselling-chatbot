"""Ontology layer: finds concerns in a query and follows their relationships."""
import re
from rdflib import Graph, Namespace, RDFS
import config

NS = Namespace("http://example.org/counselling#")
graph = Graph().parse(config.ONTOLOGY_FILE, format="turtle")
PREFIX = "PREFIX : <http://example.org/counselling#> PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> "


def _ask(sparql, **bindings):
    return list(graph.query(PREFIX + sparql, initBindings=bindings))


def label(node):
    return str(graph.value(node, RDFS.label) or graph.value(node, NS.title) or node.split("#")[-1])


def find_concerns(query):
    """Return the concerns whose keywords appear in the query as whole words."""
    text = query.lower().replace("\u2019", "'")
    found = []
    for concern, keyword in _ask("SELECT ?c ?k WHERE { ?c :keyword ?k } ORDER BY ?c ?k"):
        if re.search(rf"\b{re.escape(str(keyword).lower())}\b", text) and concern not in found:
            found.append(concern)
    return found


def is_high_risk(concern):
    return bool(_ask("SELECT ?x WHERE { ?c a/rdfs:subClassOf* :HighRiskConcern . BIND(1 AS ?x) }", c=concern))


def related(concern):
    return [r[0] for r in _ask("SELECT ?r WHERE { ?c :relatedTo ?r } ORDER BY ?r", c=concern)]


def documents(concern):
    return [str(r[0]) for r in _ask(
        "SELECT ?f WHERE { ?c :recommendsResource/:fileName ?f } ORDER BY ?f", c=concern)]


def referrals(concern):
    """Direct referrals, plus those inherited from the concern's class or any superclass."""
    rows = _ask("""SELECT DISTINCT ?t ?d WHERE {
        { ?c :requiresReferral ?s } UNION { ?c :supportedBy ?s }
        UNION { ?c a/rdfs:subClassOf* ?class . ?class :defaultReferral ?s }
        ?s :title ?t ; :description ?d } ORDER BY ?t""", c=concern)
    return [(str(t), str(d)) for t, d in rows]


def analyse(query):
    """Everything the RAG pipeline needs from the ontology for one query."""
    direct = find_concerns(query)
    linked = [r for c in direct for r in related(c) if r not in direct]
    linked = list(dict.fromkeys(linked))
    return {
        "concerns": [label(c) for c in direct],
        "related": [label(c) for c in linked],
        "high_risk": any(is_high_risk(c) for c in direct),
        "files": sorted({f for c in direct + linked for f in documents(c)}),
        "referrals": list(dict.fromkeys(r for c in direct for r in referrals(c))),
    }


if __name__ == "__main__":   # python knowledge.py  -> evidence for screenshot E5
    print(f"Ontology loaded: {len(graph)} triples\n\nClasses")
    for cls, parent in _ask("SELECT ?c ?p WHERE { ?c a <http://www.w3.org/2002/07/owl#Class> OPTIONAL { ?c rdfs:subClassOf ?p } } ORDER BY ?c"):
        print(f"  {label(cls)}" + (f"  (subclass of {label(parent)})" if parent else ""))
    print("\nConcerns")
    for (c,) in _ask("SELECT DISTINCT ?c WHERE { ?c :keyword ?k } ORDER BY ?c"):
        print(f"  {label(c)}\n     related to : {', '.join(map(label, related(c))) or '-'}"
              f"\n     documents  : {', '.join(documents(c)) or '-'}"
              f"\n     referral   : {', '.join(t for t, _ in referrals(c)) or '-'}")
