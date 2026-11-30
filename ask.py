"""Look at one patient's unified picture.

  python ask.py "Christopher Robinson"        # by name as System A knows them
  python ask.py T009 --draw                   # by synthetic id, and save a picture of their graph

Prints which records were linked from each source, the GraphRAG findings, and the
context an LLM would receive. With ANTHROPIC_API_KEY set (and `pip install anthropic`),
also asks an LLM to write the clinician-facing summary from that context only.
"""
import argparse
import json
import os

from pgr.graph import PatientGraph
from pgr.linkage import link, load

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, OUT = os.path.join(HERE, "data"), os.path.join(HERE, "results")
PROMPT = ("You support a clinician. Using ONLY the context below, list each concern in one line with the "
          "record ids that support it, then one line on what to check with the patient. Do not add facts.\n\n")


def find_person(src, clusters, query):
    truth_path = os.path.join(DATA, "_truth.json")
    if query.upper().startswith("T") and os.path.exists(truth_path):
        rid = json.load(open(truth_path))["source_ids"][query.upper()]["A"]
        return clusters[rid]
    for r in src["A"]:
        if r["resourceType"] == "Patient" and r["name"].lower() == query.lower():
            return clusters[r["id"]]
    raise SystemExit(f"No System A patient called {query!r}")


def draw(pg, person, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    P = f"P:{person}"
    H = nx.Graph()
    srcs = {}
    for _, v, d in pg.G.out_edges(P, data=True):
        if d["rel"] in ("PRESCRIBED", "FILLED", "DIAGNOSED", "ALLERGIC_TO", "SCREENED", "LAB", "LIVES_IN"):
            n = v.split(":", 1)[1] + (" (area)" if v.startswith("Area:") else "")
            srcs.setdefault(n, set()).add(d["src"])
    for n, s in srcs.items():
        H.add_edge("Patient", n, color="#999", label="+".join(sorted(s)))
    for f in pg.local_search(person):
        key = [k for k in f["key"] if k in H]
        others = [n for n in H if n != "Patient" and n.split(" (")[0] in f["explanation"] and n not in key]
        for a_, b_ in [(key[i], key[j]) for i in range(len(key)) for j in range(i + 1, len(key))] + \
                [(key[0], o) for o in others if key]:
            H.add_edge(a_, b_, color="#E45756", finding=f["type"], label=f["type"])
    pos = nx.spring_layout(H, seed=2, k=1.2)
    fig, ax = plt.subplots(figsize=(11, 8))
    nx.draw_networkx_edges(H, pos, ax=ax, edge_color=[H[a][b]["color"] for a, b in H.edges],
                           width=[3.5 if "finding" in H[a][b] else 1.5 for a, b in H.edges])
    nx.draw_networkx_nodes(H, pos, ax=ax, node_color=["#333" if n == "Patient" else "#ddd" for n in H], node_size=900)
    nx.draw_networkx_labels(H, pos, ax=ax, font_size=8)
    nx.draw_networkx_edge_labels(H, pos, ax=ax, font_size=7,
                                 edge_labels={(a_, b_): d["label"] for a_, b_, d in H.edges(data=True)})
    ax.plot([], [], color="#999", lw=2, label="fact, labelled with its sources (A, B = health systems, C = claims)")
    ax.plot([], [], color="#E45756", lw=3, label="cross-source finding")
    ax.legend(loc="lower left")
    ax.set_title("One patient's linked picture: where each fact came from")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patient")
    ap.add_argument("--draw", action="store_true")
    args = ap.parse_args()
    src, area = load(DATA)
    clusters = link(src)
    pg = PatientGraph(src, area, clusters)
    person = find_person(src, clusters, args.patient)

    recs = pg.facts[person]
    print("Linked records:", {s: sum(r["id"][0] == s for r in recs) for s in "ABC"}, "(A, B = health systems, C = claims)")
    print("Identities linked:", [pg.names[r["id"]] for r in recs if r["resourceType"] in ("Patient", "Coverage")])
    findings, ids, ctx = pg.context(person)
    print(f"\n{len(findings)} finding(s); context = {len(ids)} records instead of all {len(recs)}\n")
    print(ctx)

    if os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic
        msg = anthropic.Anthropic().messages.create(model=os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5"),
                                                    max_tokens=500, messages=[{"role": "user", "content": PROMPT + ctx}])
        print("\nLLM summary:\n" + msg.content[0].text)
    if args.draw:
        os.makedirs(OUT, exist_ok=True)
        print("\nSaved", draw(pg, person, os.path.join(OUT, f"patient_{args.patient.replace(' ', '_')}.png")))


if __name__ == "__main__":
    main()
