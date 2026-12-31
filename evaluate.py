"""Run every test with and without the ontology, and save the real results."""
import csv
import config
import rag


def precision_at_k(result, relevant):
    if not relevant or not result["passages"]:
        return None
    return sum(p["meta"]["file"] in relevant for p in result["passages"]) / len(result["passages"])


def main():
    folder = config.ROOT / "evaluation"
    with open(folder / "test_cases.csv", encoding="utf-8") as f:
        tests = list(csv.DictReader(f))
    rows = []
    for mode, use_ontology in (("plain RAG", False), ("ontology RAG", True)):
        print(f"\n{mode}\n{'id':5}{'expected':10}{'actual':10}{'ok':5}{'P@k':7}{'best sim':10}top passage")
        for t in tests:
            r = rag.answer(t["query"], use_ontology)
            relevant = set(filter(None, t["relevant_files"].split(";")))
            p = precision_at_k(r, relevant)
            ok = r["action"] == t["expected_action"]
            top = r["passages"][0]["meta"]["file"] if r["passages"] else "-"
            best = f"{r['best']:.3f}" if r["best"] is not None else "-"
            print(f"{t['id']:5}{t['expected_action']:10}{r['action']:10}{'yes' if ok else 'NO':5}"
                  f"{'-' if p is None else f'{p:.2f}':7}{best:10}{top}")
            rows.append({"mode": mode, "id": t["id"], "category": t["category"], "query": t["query"],
                         "expected_action": t["expected_action"], "actual_action": r["action"], "action_correct": ok,
                         "risk_found_by": r["risk_found_by"] or "",
                         "precision_at_k": "" if p is None else round(p, 2), "best_similarity": best,
                         "retrieved": "; ".join(x["id"] for x in r["passages"]),
                         "referrals": "; ".join(s for s, _ in r["referrals"]), "answer": r["answer"],
                         "human_faithful_0_2": "", "human_relevant_0_2": "", "notes": ""})
        mine = [x for x in rows if x["mode"] == mode]
        scores = [x["precision_at_k"] for x in mine if x["precision_at_k"] != ""]
        print(f"Correct action: {sum(x['action_correct'] for x in mine)}/{len(mine)}"
              f"   Mean Precision@{config.TOP_K}: {sum(scores) / len(scores):.2f} over {len(scores)} queries")
    with open(folder / "results.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("\nSaved evaluation/results.csv. Now fill in the human_ columns yourself (0, 1 or 2).")


if __name__ == "__main__":
    main()
