"""Is GraphRAG worth it for the fragmented-patient-record problem?

Compares four ways of giving an LLM a patient's picture, on 30 planted cross-source issues:
  1. Single EHR    : everything System A has on the patient (today's view)
  2. Vector RAG    : top-k most similar records from ALL sources, no record linkage
  3. Linked dump   : link the records (MPI), then hand the LLM every record for the person
  4. GraphRAG      : linked records in a graph + knowledge layer; hand over only the findings
                     and the records that prove them

Metric: an issue counts as "evidenced" if every record needed to see it is in the context.
That is an upper bound for methods 1-3 (it assumes the LLM then spots it); GraphRAG
also has to detect it itself. Also measured: context size, and false alarms.
"""
import json
import os
import sys
from collections import defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from pgr.graph import PatientGraph
from pgr.linkage import evaluate_linkage, link, load

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, OUT = os.path.join(HERE, "data"), os.path.join(HERE, "results")
QUESTIONS = {"safety": "medication safety concern: drug interaction, allergy, diagnosis, prescription",
             "barriers": "missed medication, pharmacy fill, refill, social screen, food, transportation, HbA1c"}
INTENT = {"ddi": "safety", "dup": "safety", "allergy": "safety", "hidden_dx": "safety",
          "adherence": "barriers", "food": "barriers"}
K_VECTOR = 15


def main():
    src, area = load(DATA)
    truth = json.load(open(os.path.join(DATA, "_truth.json")))
    out = ["# Results: is GraphRAG worth it for fragmented patient records?", ""]

    # ---- 1. linkage quality, three linkers ----
    out += ["## Record linkage", "", "| Linker | Precision | Recall | False merges | Missed links |", "| --- | --- | --- | --- | --- |"]
    linked = {}
    for m in ("exact", "weighted", "loose"):
        linked[m] = link(src, m)
        e = evaluate_linkage(linked[m], truth)
        out.append(f"| {m} | {e['precision']:.3f} | {e['recall']:.3f} | {e['false_merges']} | {e['missed_links']} |")

    graphs = {m: PatientGraph(src, area, linked[m]) for m in linked}
    pg = graphs["weighted"]
    cl = linked["weighted"]
    a_rec = {tid: ids["A"] for tid, ids in truth["source_ids"].items() if "A" in ids}

    # ---- vector index over every record from every source ----
    all_ids = sorted(pg.text)
    # light stemming so "prescriptions"/"prescription" match, as a neural embedding would
    import re
    stem = lambda w: re.sub(r"(ies|es|s)$", "", w) if len(w) > 4 else w
    vec = TfidfVectorizer(sublinear_tf=True,
                          analyzer=lambda t: [stem(w) for w in re.findall(r"[a-z0-9]+", t.lower())])
    M = vec.fit_transform([pg.text[i] for i in all_ids])

    def vector_ctx(tid, intent):
        p = truth["patients"][tid]
        q = f"{p['first']} {p['last']} born {p['dob']} {QUESTIONS[intent]}"
        sims = cosine_similarity(vec.transform([q]), M)[0]
        return [all_ids[i] for i in sims.argsort()[::-1][:K_VECTOR]]

    def linked_vector_ctx(tid, intent):
        """Link first, then ordinary vector search restricted to this person's records."""
        own = [r["id"] for r in pg.facts[cl[a_rec[tid]]]]
        sims = cosine_similarity(vec.transform([QUESTIONS[intent]]), M[[all_ids.index(i) for i in own]])[0]
        return [own[i] for i in sims.argsort()[::-1][:K_VECTOR]]

    def single_ctx(tid, _):
        return [r["id"] for r in pg.facts[cl[a_rec[tid]]] if r["id"][0] == "A"]

    def dump_ctx(tid, _):
        return [r["id"] for r in pg.facts[cl[a_rec[tid]]]]

    def graph_ctx(tid, intent, g=pg, c=cl):
        return g.context(c[a_rec[tid]], intent)[1]

    methods = {"Single EHR (System A)": single_ctx, "Vector RAG (no linkage)": vector_ctx,
               "Linkage + vector RAG": linked_vector_ctx,
               "Linked record dump": dump_ctx, "GraphRAG": graph_ctx}

    # ---- 2. evidence recall per method ----
    hit = defaultdict(lambda: defaultdict(list))
    size = defaultdict(list)
    for iss in truth["issues"]:
        tid, intent = iss["patient"], INTENT[iss["type"]]
        for name, fn in methods.items():
            ctx = set(fn(tid, intent))
            hit[name][iss["type"]].append(all(e in ctx for e in iss["evidence"]))
    flagged = {tid for tid in a_rec if pg.local_search(cl[a_rec[tid]])}
    for tid in flagged:                      # context size on patients that have something to report
        for intent in QUESTIONS:
            for name, fn in methods.items():
                ids = fn(tid, intent)
                size[name].append(sum(len(pg.text[i]) for i in ids) / 4)       # ~4 characters per token

    types = ["ddi", "dup", "allergy", "hidden_dx", "adherence", "food"]
    out += ["", "## Can the method see each planted issue? (share of issues with all evidence in context)", "",
            "| Method | " + " | ".join(types) + " | All 30 | Context per question (avg tokens) |",
            "| --- | " + " | ".join("---" for _ in types) + " | --- | --- |"]
    for name in methods:
        cells = [f"{sum(hit[name][t])}/{len(hit[name][t])}" for t in types]
        tot = sum(sum(v) for v in hit[name].values())
        out.append(f"| {name} | " + " | ".join(cells) + f" | {tot}/30 | {sum(size[name]) / len(size[name]):.0f} |")

    # ---- 3. GraphRAG detection precision, with each linker ----
    out += ["", "## GraphRAG flags: correct vs false alarms, by linker", "",
            "| Linker | Planted issues detected | False alarms | Patients with a false alarm |", "| --- | --- | --- | --- |"]
    gold = {(i["patient"], i["type"], tuple(i["key"])) for i in truth["issues"]}
    examples = []
    for m, g in graphs.items():
        found, false = set(), []
        for tid in a_rec:
            for f in g.local_search(linked[m][a_rec[tid]]):
                k = (tid, f["type"], tuple(f["key"]))
                (found.add(k) if k in gold else false.append((tid, f)))
        out.append(f"| {m} | {len(found)}/30 | {len(false)} | {len({t for t, _ in false})} |")
        if m == "loose":
            examples = false[:3]
    if examples:
        out += ["", "False alarms from the loose linker (twins / same-name people merged):"]
        out += [f"- {t}: [{f['type']}] {f['explanation']}" for t, f in examples]

    # ---- 4. one worked example ----
    ex = next(i for i in truth["issues"] if i["type"] == "ddi")
    f, ids, ctx = pg.context(cl[a_rec[ex["patient"]]], "safety")
    out += ["", f"## Example GraphRAG context for patient {ex['patient']} (what the LLM would receive)", "", "```", ctx, "```"]

    report = "\n".join(out)
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "results.md"), "w").write(report + "\n")
    print(report)


if __name__ == "__main__":
    sys.exit(main())
