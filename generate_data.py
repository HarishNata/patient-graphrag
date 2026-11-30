"""Generate synthetic, fragmented patient data: two health-system EHRs, one insurer's
claims, and area-level social data. FHIR-like JSON so real exports can replace it later.

  data/system_a.json   EHR of "System A" (stands in for e.g. an academic medical centre)
  data/system_b.json   EHR of "System B" (stands in for a second regional health system)
  data/claims.json     payer claims: pharmacy fills + professional claims from any provider
  data/area.json       ZIP -> synthetic deprivation decile and distance to pharmacy
  data/_truth.json     answer key (true identities + injected issues); evaluation only

Every patient is fictional. Each "issue" is planted so its evidence is split across
sources, which is exactly the fragmentation problem the tool is meant to solve.
"""
import json
import os
import random
from datetime import date, timedelta

R = random.Random(42)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
START, END = date(2026, 1, 1), date(2026, 10, 31)

NICK = {"William": "Bill", "Robert": "Bob", "Elizabeth": "Liz", "Jennifer": "Jen", "Michael": "Mike",
        "Katherine": "Kate", "James": "Jim", "Margaret": "Peggy", "Richard": "Rick", "Patricia": "Pat",
        "Thomas": "Tom", "Deborah": "Debbie", "Joseph": "Joe", "Susan": "Sue", "Christopher": "Chris",
        "Barbara": "Barb", "Daniel": "Dan", "Jessica": "Jess", "Anthony": "Tony", "Samantha": "Sam"}
LAST = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Miller", "Davis", "Wilson", "Anderson", "Taylor",
        "Thomas", "Moore", "Jackson", "Martin", "Lee", "Thompson", "White", "Harris", "Clark", "Lewis",
        "Robinson", "Walker", "Young", "Allen", "King", "Wright", "Scott", "Green", "Baker", "Adams"]
ZIPS = {"43201": (4, 0.6), "43203": (9, 2.8), "43205": (8, 2.1), "43206": (6, 1.0), "43207": (9, 3.5),
        "43211": (10, 3.9), "43214": (2, 0.5), "43220": (1, 0.7), "43221": (2, 0.9), "43223": (9, 3.1)}
HIGH_DEP = [z for z, (d, _) in ZIPS.items() if d >= 8]
LOW_DEP = [z for z, (d, _) in ZIPS.items() if d < 8]

SCENARIOS = {
    "ddi": [("warfarin", "Coumadin 5 mg", "Atrial fibrillation", "ibuprofen", "Motrin 600 mg"),
            ("lisinopril", "lisinopril 20 mg", "Hypertension", "spironolactone", "Aldactone 25 mg"),
            ("simvastatin", "simvastatin 40 mg", "Hyperlipidemia", "clarithromycin", "Biaxin 500 mg"),
            ("sertraline", "sertraline 100 mg", "Depression", "tramadol", "Ultram 50 mg")],
}
NOISE_MEDS = [("amlodipine 5 mg", "Hypertension", "I10"), ("levothyroxine 75 mcg", "Hypothyroidism", "E03.9"),
              ("omeprazole 20 mg", "Gastro-esophageal reflux disease", "K21.9")]


class Store:
    def __init__(self):
        self.data = {"A": [], "B": [], "C": []}
        self.n = {"A": 0, "B": 0, "C": 0}

    def add(self, src, rec):
        self.n[src] += 1
        rec["id"] = f"{src}-{self.n[src]:05d}"
        self.data[src].append(rec)
        return rec["id"]


def rdate(a=START, b=END):
    return a + timedelta(days=R.randint(0, (b - a).days))


def phone():
    return f"614-555-{R.randint(1000, 9999)}"


def make_people(n=40):
    people, used = [], set()
    firsts = list(NICK)
    while len(people) < n:
        f, l = R.choice(firsts), R.choice(LAST)
        if (f, l) in used:
            continue
        used.add((f, l))
        dob = date(R.randint(1945, 1985), R.randint(1, 12), R.randint(1, 28))
        people.append({"true_id": f"T{len(people) + 1:03d}", "first": f, "last": l, "dob": dob.isoformat(),
                       "sex": R.choice("MF"), "zip": R.choice(LOW_DEP), "phone": phone(),
                       "member_id": f"M{R.randint(10 ** 7, 10 ** 8 - 1)}"})
    return people


def variant_b(p):
    """How System B registers the same person: nicknames, hyphenated or misspelt surnames,
    US date format, missing phone, a move."""
    first = NICK[p["first"]] if R.random() < 0.5 else p["first"]
    last = p["last"]
    r = R.random()
    if r < 0.1:
        last = f"{last}-{R.choice(LAST)}"
    elif r < 0.2:
        i = R.randint(1, len(last) - 2)
        last = last[:i] + last[i + 1] + last[i] + last[i + 2:]          # swapped letters
    y, m, d = p["dob"].split("-")
    return {"first": first, "last": last, "dob": f"{m}/{d}/{y}",
            "zip": R.choice(list(ZIPS)) if R.random() < 0.1 else p["zip"],
            "phone": None if R.random() < 0.3 else p["phone"]}


def main():
    S = Store()
    people = make_people()
    types = ["ddi", "dup", "allergy", "hidden_dx", "adherence", "food"] * 5
    R.shuffle(types)
    truth = {"patients": {}, "issues": [], "decoys": [], "source_ids": {}}

    for i, p in enumerate(people):
        tid = p["true_id"]
        in_b = R.random() < 0.75
        scen = types[i] if i < len(types) else None
        if scen in ("adherence", "food"):
            p["zip"] = R.choice(HIGH_DEP)
        a_pat = S.add("A", {"resourceType": "Patient", "name": f"{p['first']} {p['last']}", "birthDate": p["dob"],
                            "gender": p["sex"], "zip": p["zip"], "phone": p["phone"], "mrn": f"A{R.randint(10**6, 10**7)}"})
        ids = {"A": a_pat}
        if in_b:
            v = variant_b(p)
            ids["B"] = S.add("B", {"resourceType": "Patient", "name": f"{v['last']}, {v['first']}",
                                   "birthDate": v["dob"], "gender": p["sex"], "zip": v["zip"], "phone": v["phone"],
                                   "mrn": f"B{R.randint(10**6, 10**7)}"})
        ids["C"] = S.add("C", {"resourceType": "Coverage", "member_id": p["member_id"],
                               "name": f"{p['last'].upper()}, {p['first'].upper()}", "birthDate": p["dob"],
                               "zip": p["zip"]})
        truth["source_ids"][tid] = ids
        truth["patients"][tid] = {k: p[k] for k in ("first", "last", "dob", "zip")} | {"in_b": in_b, "scenario": scen}
        populate(S, p, ids, in_b, scen, truth)

    # lookalikes that only exist in System B + claims: the linkage traps
    decoys = []
    for base in people[:3]:                       # same name, different birth year
        y = int(base["dob"][:4]) + R.choice([-12, 9])
        decoys.append({**base, "true_id": f"D-{base['true_id']}-age", "dob": f"{y}{base['dob'][4:]}",
                       "zip": R.choice(LOW_DEP), "phone": phone(), "member_id": f"M{R.randint(10**7, 10**8-1)}"})
    for base in [q for q in people if truth['patients'][q['true_id']]['scenario'] == 'hidden_dx'][:2]:                      # twins: same surname, DOB, address, phone
        other = R.choice([f for f in NICK if f != base["first"]])
        decoys.append({**base, "true_id": f"D-{base['true_id']}-twin", "first": other,
                       "member_id": f"M{R.randint(10**7, 10**8-1)}"})

    truth['decoys'] = [d['true_id'] for d in decoys]
    for d in decoys:
        v = variant_b(d)
        ids = {"B": S.add("B", {"resourceType": "Patient", "name": f"{v['last']}, {v['first']}", "birthDate": v["dob"],
                                "gender": d["sex"], "zip": d["zip"], "phone": d["phone"], "mrn": f"B{R.randint(10**6, 10**7)}"}),
               "C": S.add("C", {"resourceType": "Coverage", "member_id": d["member_id"],
                                "name": f"{d['last'].upper()}, {d['first'].upper()}", "birthDate": d["dob"], "zip": d["zip"]})}
        truth["source_ids"][d["true_id"]] = ids
        # decoys take an NSAID and warfarin: merged into the wrong person they create false alarms
        rx(S, "B", ids["B"], "Advil 400 mg", d)
        fills(S, ids["C"], d, "IBUPROFEN 400 MG TAB")
        rx(S, "B", ids["B"], "Coumadin 5 mg", d)
        fills(S, ids["C"], d, "WARFARIN 5 MG TAB")
        routine(S, "B", ids["B"], R.randint(4, 8))

    os.makedirs(OUT, exist_ok=True)
    for src, fname in (("A", "system_a"), ("B", "system_b"), ("C", "claims")):
        json.dump(S.data[src], open(os.path.join(OUT, f"{fname}.json"), "w"), indent=1)
    json.dump({z: {"deprivation_decile": d, "pharmacy_miles": m} for z, (d, m) in ZIPS.items()},
              open(os.path.join(OUT, "area.json"), "w"), indent=1)
    json.dump(truth, open(os.path.join(OUT, "_truth.json"), "w"), indent=1)
    print({k: len(v) for k, v in S.data.items()}, "records;", len(truth["issues"]), "planted issues;",
          len(decoys), "lookalike patients")


def rx(S, src, pid, med, p, when=None):
    return S.add(src, {"resourceType": "MedicationRequest", "patient": pid, "medication": med,
                       "authoredOn": (when or rdate(START, date(2026, 3, 1))).isoformat(), "status": "active"})


def cond(S, src, pid, text, code):
    return S.add(src, {"resourceType": "Condition", "patient": pid, "text": text, "code": code,
                       "recorded": rdate(START, date(2026, 3, 1)).isoformat()})


def fills(S, cid, p, drug, adherent=True, start=None):
    """Pharmacy claims: 30-day fills. Adherent = refilled on time; otherwise long gaps."""
    out, d = [], start or rdate(START, date(2026, 2, 15))
    while d < END:
        out.append(S.add("C", {"resourceType": "Claim", "type": "pharmacy", "member": cid, "drug": drug,
                               "fillDate": d.isoformat(), "daysSupply": 30}))
        d += timedelta(days=R.randint(28, 33) if adherent else R.randint(55, 85))
    return out


def routine(S, src, pid, n):
    """Background volume: BP readings and visits. Real records are mostly this."""
    for _ in range(n):
        S.add(src, {"resourceType": "Observation", "patient": pid, "code": "Blood pressure",
                    "value": f"{R.randint(112, 148)}/{R.randint(68, 92)} mmHg", "date": rdate().isoformat()})
        S.add(src, {"resourceType": "Encounter", "patient": pid, "type": R.choice(["office visit", "telehealth", "lab visit"]),
                    "date": rdate().isoformat()})


def sdoh_screen(S, src, pid, factor_text, positive):
    return S.add(src, {"resourceType": "Observation", "patient": pid, "category": "social-history",
                       "code": f"{factor_text} screen", "value": "positive" if positive else "negative",
                       "date": rdate(date(2026, 2, 1)).isoformat()})


def populate(S, p, ids, in_b, scen, truth):
    A, B, C = ids["A"], ids.get("B"), ids["C"]
    # background: 1-2 stable meds, recorded in A (and often B), filled on time
    for med, ctext, code in R.sample(NOISE_MEDS, R.randint(1, 2)):
        rx(S, "A", A, med, p)
        cond(S, "A", A, ctext, code)
        if in_b and R.random() < 0.6:
            rx(S, "B", B, med, p)
        fills(S, C, p, med.upper() + " TAB")
    routine(S, "A", A, R.randint(8, 14))
    if in_b:
        routine(S, "B", B, R.randint(5, 10))
        for f in ("Food insecurity", "Transportation", "Financial strain"):
            if not (scen in ("adherence", "food")):
                sdoh_screen(S, "B", B, f, R.random() < 0.08)    # a few positives with no planted issue
    for _ in range(R.randint(2, 4)):                              # visits elsewhere, only visible in claims
        S.add("C", {"resourceType": "Claim", "type": "professional", "member": C, "provider": "Other (urgent care)",
                    "dx": "J06.9 acute upper respiratory infection", "date": rdate().isoformat()})

    def issue(kind, key, evidence, note):
        truth["issues"].append({"patient": p["true_id"], "type": kind, "key": sorted(key), "evidence": evidence, "note": note})

    def second_source_rx(med, claims_name):
        """The second prescriber: System B if the patient uses it, otherwise an outside
        prescriber that only shows up as a pharmacy claim."""
        if in_b:
            when = rdate(date(2026, 4, 1), date(2026, 8, 1))
            return [rx(S, "B", B, med, p, when)], fills(S, C, p, claims_name, start=when + timedelta(days=1))
        f = fills(S, C, p, claims_name, start=rdate(date(2026, 4, 1), date(2026, 8, 1)))
        return f[:1], f

    if scen == "ddi":
        d1, m1, c1, d2, m2 = R.choice(SCENARIOS["ddi"])
        e1 = rx(S, "A", A, m1, p)
        cond(S, "A", A, c1, "")
        fills(S, C, p, d1.upper() + " TAB")
        ev, _ = second_source_rx(m2, d2.upper() + " TAB")
        issue("ddi", frozenset({d1, d2}), [e1] + ev, f"{d1} (System A) + {d2} (other prescriber)")
    elif scen == "dup":
        e1 = rx(S, "A", A, "lisinopril 20 mg", p)
        fills(S, C, p, "LISINOPRIL 20 MG TAB")
        ev, _ = second_source_rx("Vasotec 10 mg", "ENALAPRIL 10 MG TAB")
        issue("dup", frozenset({"lisinopril", "enalapril"}), [e1] + ev, "two ACE inhibitors from two prescribers")
    elif scen == "allergy":
        e1 = S.add("A", {"resourceType": "AllergyIntolerance", "patient": A, "substance": "Penicillin",
                         "reaction": "hives", "recorded": "2019-05-02"})
        ev, _ = second_source_rx("Amoxil 500 mg", "AMOXICILLIN 500 MG CAP")
        issue("allergy", frozenset({"penicillin", "amoxicillin"}), [e1] + ev, "penicillin allergy known only to System A")
    elif scen == "hidden_dx":
        if in_b:
            ev = [cond(S, "B", B, "Chronic kidney disease, stage 3 (moderate)", "N18.30"),
                  S.add("B", {"resourceType": "Observation", "patient": B, "code": "eGFR", "value": "42 mL/min/1.73m2",
                              "date": rdate(date(2026, 2, 1), date(2026, 5, 1)).isoformat()})]
        else:
            ev = [S.add("C", {"resourceType": "Claim", "type": "professional", "member": C, "provider": "Other (nephrology)",
                              "dx": "N18.30 chronic kidney disease, stage 3 unspecified", "date": rdate().isoformat()})]
        e2 = rx(S, "A", A, "ibuprofen 600 mg", p)
        fills(S, C, p, "IBUPROFEN 600 MG TAB")
        issue("hidden_dx", frozenset({"Chronic kidney disease", "ibuprofen"}), ev[:1] + [e2],
              "CKD recorded elsewhere; System A prescribes an NSAID")
    elif scen == "adherence":
        e1 = rx(S, "A", A, "metformin 1000 mg", p)
        cond(S, "A", A, "Type 2 diabetes mellitus", "E11.9")
        fl = fills(S, C, p, "METFORMIN 1000 MG TAB", adherent=False)
        if in_b:
            e3 = sdoh_screen(S, "B", B, "Transportation", True)
        else:
            e3 = S.add("C", {"resourceType": "Claim", "type": "professional", "member": C, "provider": "Other (community health center)",
                             "dx": "Z59.82 transportation insecurity", "date": rdate().isoformat()})
        issue("adherence", frozenset({"metformin"}), [e1, e3] + fl, "metformin refilled late; transport barrier recorded elsewhere")
    elif scen == "food":
        e1 = cond(S, "A", A, "Type 2 diabetes mellitus", "E11.9")
        rx(S, "A", A, "metformin 1000 mg", p)
        fills(S, C, p, "METFORMIN 1000 MG TAB")
        S.add("A", {"resourceType": "Observation", "patient": A, "code": "HbA1c", "value": "7.1 %", "date": "2026-02-10"})
        if in_b:
            e2 = S.add("B", {"resourceType": "Observation", "patient": B, "code": "HbA1c", "value": "8.9 %", "date": "2026-08-20"})
            e3 = sdoh_screen(S, "B", B, "Food insecurity", True)
        else:
            e2 = S.add("A", {"resourceType": "Observation", "patient": A, "code": "HbA1c", "value": "8.9 %", "date": "2026-08-20"})
            e3 = S.add("C", {"resourceType": "Claim", "type": "professional", "member": C, "provider": "Other (community health center)",
                             "dx": "Z59.41 food insecurity", "date": rdate().isoformat()})
        issue("food", frozenset({"Type 2 diabetes", "Food insecurity"}), [e1, e2, e3],
              "worsening HbA1c with food insecurity recorded elsewhere")


if __name__ == "__main__":
    main()
