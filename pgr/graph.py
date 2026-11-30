"""Patient knowledge graph + GraphRAG local search.

Two layers in one graph:
  patient layer   P:<person> -[PRESCRIBED|FILLED|DIAGNOSED|ALLERGIC_TO|SCREENED|LAB|LIVES_IN]-> entity
                  every edge carries its source (A, B, C) and the record id it came from
  knowledge layer Drug -[IS_A]-> Class, Class -[INTERACTS]- Class, Allergen -[CROSS_REACTS]-> Class,
                  Condition -[CAUTION]-> Class, SocialFactor -[BARRIER_TO]-> Adherence

GraphRAG local search starts at the patient node and looks for short paths that
leave the patient, pass through the knowledge layer and come back to the patient.
Each such path is a cross-source finding, and its edges say which records prove it.
"""
from collections import defaultdict
from datetime import date, timedelta

import networkx as nx

from . import knowledge as K

END = date(2026, 10, 31)


def facts_by_person(src, clusters):
    """Attach every clinical record to a person (cluster) through its patient/member reference."""
    owner = {}
    for k in src:
        for r in src[k]:
            if r["resourceType"] in ("Patient", "Coverage"):
                owner[r["id"]] = clusters[r["id"]]
    out = defaultdict(list)
    for k in src:
        for r in src[k]:
            ref = r.get("patient") or r.get("member") or r["id"]
            out[owner[ref]].append(r)
    return out


def render(r, names):
    """One record as a line of text (what a vector index or an LLM prompt would see)."""
    src = r["id"][0]
    who = names.get(r.get("patient") or r.get("member") or r["id"], "")
    t = r["resourceType"]
    if t in ("Patient", "Coverage"):
        body = f"{t} {r['name']} born {r['birthDate']} zip {r.get('zip')}"
    elif t == "MedicationRequest":
        body = f"prescription {r['medication']} on {r['authoredOn']}"
    elif t == "Condition":
        body = f"diagnosis {r['text']} {r['code']}"
    elif t == "AllergyIntolerance":
        body = f"allergy {r['substance']} ({r['reaction']})"
    elif t == "Observation":
        body = f"{r['code']} {r['value']} on {r['date']}"
    elif t == "Encounter":
        body = f"{r['type']} on {r['date']}"
    elif r.get("type") == "pharmacy":
        body = f"pharmacy fill {r['drug']} {r['daysSupply']} days on {r['fillDate']}"
    else:
        body = f"claim from {r['provider']} dx {r['dx']} on {r['date']}"
    return f"[{r['id']}] System {src} | {who} | {body}"


def pdc(fill_edges):
    """Proportion of days covered from first fill to END."""
    if not fill_edges:
        return None
    covered = set()
    first = min(date.fromisoformat(e["date"]) for e in fill_edges)
    for e in fill_edges:
        d0 = date.fromisoformat(e["date"])
        covered.update(d0 + timedelta(days=i) for i in range(e["days"]) if d0 + timedelta(days=i) <= END)
    return len(covered) / ((END - first).days + 1)


class PatientGraph:
    def __init__(self, src, area, clusters):
        self.G = nx.MultiDiGraph()
        self.area = area
        self.facts = facts_by_person(src, clusters)
        self.names = {r["id"]: r["name"] for k in src for r in src[k] if r["resourceType"] in ("Patient", "Coverage")}
        self.text = {r["id"]: render(r, self.names) for recs in self.facts.values() for r in recs}
        self._knowledge_layer()
        for person, recs in self.facts.items():
            for r in recs:
                self._add_record(f"P:{person}", r)

    # ---------- build ----------
    def _knowledge_layer(self):
        G = self.G
        for ing, cls in set(K.DRUGS.values()):
            G.add_edge(f"Drug:{ing}", f"Class:{cls}", rel="IS_A")
        for pair, risk in K.INTERACTIONS.items():
            a, b = [f"Class:{x}" if x in {c for _, c in K.DRUGS.values()} else f"Drug:{x}" for x in pair]
            G.add_edge(a, b, rel="INTERACTS", risk=risk)
            G.add_edge(b, a, rel="INTERACTS", risk=risk)
        for allergen, cls in K.ALLERGY_CLASSES.items():
            G.add_edge(f"Allergen:{allergen}", f"Class:{cls}", rel="CROSS_REACTS")
        for (cond, cls), why in K.CONDITION_CAUTIONS.items():
            G.add_edge(f"Cond:{cond}", f"Class:{cls}", rel="CAUTION", why=why)
        for f in K.ADHERENCE_BARRIERS:
            G.add_edge(f"SDOH:{f}", "Concept:Medication adherence", rel="BARRIER_TO")

    def _add_record(self, P, r):
        G, src, t = self.G, r["id"][0], r["resourceType"]
        e = {"src": src, "fact": r["id"]}
        if t in ("Patient", "Coverage"):
            G.add_node(P, kind="patient")
            if r.get("zip"):
                G.add_edge(P, f"Area:{r['zip']}", rel="LIVES_IN", **e)
        elif t == "MedicationRequest" and (d := K.normalise_drug(r["medication"])):
            G.add_edge(P, f"Drug:{d[0]}", rel="PRESCRIBED", date=r["authoredOn"], **e)
        elif t == "Claim" and r["type"] == "pharmacy" and (d := K.normalise_drug(r["drug"])):
            G.add_edge(P, f"Drug:{d[0]}", rel="FILLED", date=r["fillDate"], days=r["daysSupply"], **e)
        elif t == "Claim":
            if c := K.normalise_condition(r["dx"]):
                G.add_edge(P, f"Cond:{c}", rel="DIAGNOSED", **e)
            if s := K.normalise_sdoh(r["dx"]):
                G.add_edge(P, f"SDOH:{s}", rel="SCREENED", **e)
        elif t == "Condition" and (c := K.normalise_condition(r["text"] + " " + r["code"])):
            G.add_edge(P, f"Cond:{c}", rel="DIAGNOSED", **e)
        elif t == "AllergyIntolerance":
            G.add_edge(P, f"Allergen:{r['substance'].lower()}", rel="ALLERGIC_TO", **e)
        elif t == "Observation" and r.get("category") == "social-history" and r["value"] == "positive":
            if s := K.normalise_sdoh(r["code"]):
                G.add_edge(P, f"SDOH:{s}", rel="SCREENED", **e)
        elif t == "Observation" and r["code"] in ("HbA1c", "eGFR"):
            G.add_edge(P, f"Lab:{r['code']}", rel="LAB", value=float(r["value"].split()[0]), date=r["date"], **e)

    # ---------- query ----------
    def _edges(self, P, rel):
        return [(v, d) for _, v, d in self.G.out_edges(P, data=True) if d["rel"] == rel]

    def _drug_evidence(self, P, drug):
        """Records that show the patient is on a drug: every prescription + the first fill."""
        rx = [d["fact"] for v, d in self._edges(P, "PRESCRIBED") if v == drug]
        fills = sorted((d["date"], d["fact"]) for v, d in self._edges(P, "FILLED") if v == drug)
        return rx + [f for _, f in fills[:1]], {d["src"] for v, d in self._edges(P, "PRESCRIBED") + self._edges(P, "FILLED") if v == drug}

    def local_search(self, person, intent="all"):
        """Return findings: dicts with type, key, explanation, evidence (record ids)."""
        G, P = self.G, f"P:{person}"
        if P not in G:
            return []
        drugs = {v for v, _ in self._edges(P, "PRESCRIBED") + self._edges(P, "FILLED")}
        cls = {d: next(t for _, t, x in G.out_edges(d, data=True) if x["rel"] == "IS_A") for d in drugs}
        findings = []

        def add(kind, key, why, evidence):
            findings.append({"type": kind, "key": sorted(key), "explanation": why, "evidence": sorted(set(evidence))})

        if intent in ("all", "safety"):
            dl = sorted(drugs)
            for i, d1 in enumerate(dl):
                for d2 in dl[i + 1:]:
                    n1, n2 = {d1, cls[d1]}, {d2, cls[d2]}
                    risk = next((x["risk"] for a in n1 for _, b, x in G.out_edges(a, data=True)
                                 if x["rel"] == "INTERACTS" and b in n2), None)
                    ev1, s1 = self._drug_evidence(P, d1)
                    ev2, s2 = self._drug_evidence(P, d2)
                    i1, i2 = d1.split(":")[1], d2.split(":")[1]
                    if risk:
                        add("ddi", {i1, i2}, f"{i1} (sources {','.join(sorted(s1))}) + {i2} (sources {','.join(sorted(s2))}): {risk}", ev1 + ev2)
                    if cls[d1] == cls[d2] and cls[d1].split(":")[1] in K.DUPLICATE_CLASSES:
                        add("dup", {i1, i2}, f"two {cls[d1].split(':')[1]}s: {i1} and {i2} (sources {','.join(sorted(s1 | s2))})", ev1 + ev2)
            for allergen, ad in self._edges(P, "ALLERGIC_TO"):
                for _, c, x in G.out_edges(allergen, data=True):
                    for d in drugs:
                        if x["rel"] == "CROSS_REACTS" and cls[d] == c:
                            ev, s = self._drug_evidence(P, d)
                            add("allergy", {allergen.split(":")[1], d.split(":")[1]},
                                f"{allergen.split(':')[1]} allergy (source {ad['src']}) but {d.split(':')[1]} from source(s) {','.join(sorted(s))}",
                                [ad["fact"]] + ev)
            for cond, cd in {v: d for v, d in self._edges(P, "DIAGNOSED")}.items():
                cfacts = [d["fact"] for v, d in self._edges(P, "DIAGNOSED") if v == cond]
                for _, c, x in G.out_edges(cond, data=True):
                    for d in drugs:
                        if x["rel"] == "CAUTION" and cls[d] == c:
                            ev, s = self._drug_evidence(P, d)
                            add("hidden_dx", {cond.split(":")[1], d.split(":")[1]},
                                f"{cond.split(':')[1]} (source {cd['src']}) + {d.split(':')[1]} (source(s) {','.join(sorted(s))}): {x['why']}",
                                cfacts + ev)

        if intent in ("all", "barriers"):
            barriers = [(v, d) for v, d in self._edges(P, "SCREENED")
                        if any(x["rel"] == "BARRIER_TO" for _, _, x in G.out_edges(v, data=True))]
            areas = sorted({v for v, _ in self._edges(P, "LIVES_IN")})
            deprived = [a for a in areas if self.area.get(a.split(":")[1], {}).get("deprivation_decile", 0) >= K.HIGH_DEPRIVATION_DECILE]
            for d in {v for v, _ in self._edges(P, "PRESCRIBED")}:
                fills = [x for v, x in self._edges(P, "FILLED") if v == d]
                p = pdc(fills)
                if p is not None and p < K.PDC_THRESHOLD:
                    why = [b.split(":")[1] for b, _ in barriers] + [f"lives in high-deprivation area {a.split(':')[1]}" for a in deprived]
                    add("adherence", {d.split(":")[1]},
                        f"{d.split(':')[1]} covered {p:.0%} of days (claims)" + (f"; possible barriers: {', '.join(why)}" if why else ""),
                        [x["fact"] for v, x in self._edges(P, "PRESCRIBED") if v == d] + [x["fact"] for x in fills] + [x["fact"] for _, x in barriers])
            labs = sorted((x["date"], x["value"], x["fact"]) for v, x in self._edges(P, "LAB") if v == "Lab:HbA1c")
            diab = [x["fact"] for v, x in self._edges(P, "DIAGNOSED") if v == "Cond:Type 2 diabetes"]
            food = [x["fact"] for v, x in self._edges(P, "SCREENED") if v == "SDOH:Food insecurity"]
            if diab and food and labs and labs[-1][1] >= K.A1C_POOR_CONTROL:
                add("food", {"Type 2 diabetes", "Food insecurity"},
                    f"HbA1c rose to {labs[-1][1]}% with food insecurity recorded", diab + [labs[-1][2]] + food)
        return findings

    def context(self, person, intent="all"):
        """What GraphRAG hands to the LLM: a short header + findings + the records that prove them."""
        findings = self.local_search(person, intent)
        P = f"P:{person}"
        meds = sorted({v.split(":")[1] for v, _ in self._edges(P, "PRESCRIBED") + self._edges(P, "FILLED")})
        lines = [f"PATIENT {person}: medications across all sources: {', '.join(meds) or 'none'}"]
        ids = []
        for f in findings:
            lines.append(f"FINDING [{f['type']}] {f['explanation']}")
            ids += f["evidence"]
        ids = sorted(set(ids))
        lines += ["EVIDENCE:"] + [f"  {self.text[i]}" for i in ids]
        return findings, ids, "\n".join(lines)
