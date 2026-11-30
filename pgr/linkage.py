"""Record linkage: which records in System A, System B and the claims belong to the same person?

This is the step that actually recovers the "lost" patient picture. GraphRAG cannot
connect records that were never linked to the same person. Real deployments use an
enterprise master patient index (EMPI) or an HIE's record locator; this is a small
version with the usual ingredients: blocking, normalisation, weighted field scores.
"""
import json
import os
from difflib import SequenceMatcher

NICK = {"bill": "william", "bob": "robert", "liz": "elizabeth", "jen": "jennifer", "mike": "michael",
        "kate": "katherine", "jim": "james", "peggy": "margaret", "rick": "richard", "pat": "patricia",
        "tom": "thomas", "debbie": "deborah", "joe": "joseph", "sue": "susan", "chris": "christopher",
        "barb": "barbara", "dan": "daniel", "jess": "jessica", "tony": "anthony", "sam": "samantha"}


def load(data_dir):
    src = {k: json.load(open(os.path.join(data_dir, f"{f}.json")))
           for k, f in (("A", "system_a"), ("B", "system_b"), ("C", "claims"))}
    area = json.load(open(os.path.join(data_dir, "area.json")))
    return src, area


def identity(rec):
    """Pull a comparable identity out of three different registration formats."""
    name = rec["name"]
    if "," in name:
        last, first = [x.strip() for x in name.split(",", 1)]
    else:
        first, last = name.split(" ", 1)
    dob = rec["birthDate"]
    if "/" in dob:
        m, d, y = dob.split("/")
        dob = f"{y}-{m}-{d}"
    first_raw, last_raw = first.lower(), last.lower()
    return {"id": rec["id"], "first_raw": first_raw, "last_raw": last_raw,
            "first": NICK.get(first_raw, first_raw), "last": last_raw.split("-")[0],
            "dob": dob, "zip": rec.get("zip"), "phone": rec.get("phone")}


def score(a, b):
    s = 0.40 if a["first"] == b["first"] else 0.0       # after nickname normalisation
    lsim = SequenceMatcher(None, a["last"], b["last"]).ratio()
    s += 0.35 * lsim if lsim >= 0.75 else 0
    s += 0.10 if a["zip"] and a["zip"] == b["zip"] else 0
    s += 0.15 if a["phone"] and a["phone"] == b["phone"] else 0
    return s


def link(src, method="weighted", threshold=0.70):
    """Returns {source patient-record id -> cluster id}.
    method: 'weighted' (default), 'exact' (raw name + DOB must match exactly),
            'loose' (surname + DOB only: over-merges twins)."""
    people = {k: [identity(r) for r in src[k] if r["resourceType"] in ("Patient", "Coverage")] for k in src}
    clusters = {}
    anchors = []                                    # one entry per cluster: list of identities
    for a in people["A"]:                           # System A is the home system: each record = one person
        clusters[a["id"]] = len(anchors)
        anchors.append([a])

    def match(x):
        best, best_s = None, 0
        for cid, members in enumerate(anchors):
            for m in members:
                if m["dob"] != x["dob"]:            # blocking: only compare same birth date
                    continue
                if method == "exact":
                    s = 1.0 if (m["first_raw"], m["last_raw"]) == (x["first_raw"], x["last_raw"]) else 0
                elif method == "loose":
                    s = 1.0 if m["last"] == x["last"] else 0
                else:
                    s = score(m, x)
                if s > best_s:
                    best, best_s = cid, s
        return best if best_s >= (threshold if method == "weighted" else 1.0) else None

    for k in ("B", "C"):
        for x in people[k]:
            cid = match(x)
            if cid is None:                         # nobody known: a new person
                cid = len(anchors)
                anchors.append([])
            anchors[cid].append(x)
            clusters[x["id"]] = cid
    return clusters


def evaluate_linkage(clusters, truth):
    """Pairwise precision/recall against the answer key."""
    true_of = {rid: tid for tid, ids in truth["source_ids"].items() for rid in ids.values()}
    rids = sorted(clusters)
    tp = fp = fn = 0
    for i, a in enumerate(rids):
        for b in rids[i + 1:]:
            same_pred, same_true = clusters[a] == clusters[b], true_of[a] == true_of[b]
            tp += same_pred and same_true
            fp += same_pred and not same_true
            fn += same_true and not same_pred
    return {"precision": tp / (tp + fp) if tp + fp else 1.0, "recall": tp / (tp + fn) if tp + fn else 1.0,
            "false_merges": fp, "missed_links": fn}
