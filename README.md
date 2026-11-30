# patient-graphrag

**A unified, risk-aware patient picture across health systems, insurance claims and social factors, built and tested with GraphRAG.**

> ⚠️ **Research prototype. Synthetic data only. Not for clinical use.**
> Every patient in this repository is fictional. The clinical and social rules are small
> illustrative tables, not a validated knowledge base.

---

## The problem

A patient is often seen at more than one health system: for example, an academic medical
centre and a regional hospital network in the same city. Each electronic health record (EHR)
holds only part of the story:

- **System A** knows about the warfarin it prescribed, but not the ibuprofen prescribed at System B.
- **System B** recorded the patient's kidney disease, but System A never sees that diagnosis.
- **The insurer's claims** show late refills and visits to urgent care or a community health
  centre that neither EHR sees.
- **Socioeconomic factors** (food insecurity, transportation, financial strain, housing,
  neighbourhood deprivation) are rarely coded in the EHR at all, yet they shape whether a
  patient can get care and take their medicines.

Data is lost between systems, so no clinician sees the full patient picture.

## The question

**Is GraphRAG worth using to rebuild that full picture and hand it to an LLM, or would
something simpler work just as well?**

This repo builds the tool *and* the experiment that answers that question.

## How it works

```
 System A EHR ─┐                          ┌─ normalise codes ─┐
 System B EHR ─┼─► 1. RECORD LINKAGE ────►│  drug names,      ├─► 3. PATIENT GRAPH ─► 4. LOCAL SEARCH ─► 5. LLM
 Claims ───────┤   (who is who?)          │  diagnoses,       │   patient layer +      (cross-source       (explains,
 Area data ────┘                          │  social-risk codes│   knowledge layer      risk findings)      cites records)
                                          └───────────────────┘
```

1. **Record linkage:** matches the same person across sources despite nicknames, typos,
   "Last, First" formats, different date formats and missing phones. Twins and same-name
   patients are the traps.
2. **Normalisation:** "Coumadin", "warfarin" and "WARFARIN 5 MG TAB" become one ingredient.
   ICD-10 codes and free-text diagnoses map to one condition. Screening answers and Z codes
   map to one social factor.
3. **Patient knowledge graph:** every fact is an edge from the patient that remembers its
   source and record id. A knowledge layer links drugs to classes, interactions, allergy
   cross-reactions, condition cautions and social barriers.
4. **GraphRAG local search:** starts at the patient and finds paths through the knowledge
   layer that come back to the patient. Each path is a finding plus the records that prove it.
5. **LLM (optional):** receives only the findings and their evidence and writes a short,
   cited summary. Deterministic code detects; the LLM explains.

### Risk factors detected

| Category | Examples |
| --- | --- |
| Medication safety | Drug–drug interactions across prescribers, duplicate therapy, allergy conflicts, drug–condition cautions where the diagnosis lives elsewhere |
| Adherence and access | Low proportion of days covered (PDC < 0.80) from pharmacy claims, explained by linked barriers |
| Social determinants | Food insecurity, transportation insecurity, financial strain, housing instability, area deprivation |
| Combined risks | Rising HbA1c in a patient with diabetes and food insecurity |

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/HarishNata/patient-graphrag.git
cd patient-graphrag
pip install networkx scikit-learn matplotlib

python generate_data.py          # create synthetic sources (already included in data/)
python evaluate.py               # run the experiment → results/results.md
python ask.py T018 --draw        # one patient's unified picture + diagram
python ask.py "Katherine White"  # same, by the name System A uses
```

Everything runs offline with no API key. To get LLM-written summaries:

```bash
pip install anthropic
export ANTHROPIC_API_KEY=...     # optional; CLAUDE_MODEL sets the model
python ask.py T018
```

### Example output

```
FINDING [adherence] metformin covered 43% of days (claims); possible barriers:
        Transportation insecurity, lives in high-deprivation area 43223
EVIDENCE:
  [A-00513] System A | Katherine White   | prescription metformin 1000 mg on 2026-02-01
  [B-00288] System B | Wihte, Kate       | Transportation screen positive on 2026-05-07
  [C-00534] System C | WHITE, KATHERINE  | pharmacy fill METFORMIN 1000 MG TAB 30 days on 2026-01-23
  ...
```

Three spellings of the same person, three sources, one finding.

## Results so far

The prototype's test data has 40 synthetic patients (~3,000 records) with 30 planted cross-source problems (5 each of
interaction, duplicate therapy, allergy conflict, hidden diagnosis, adherence gap and
food insecurity) plus 5 lookalike patients, including twins.

**Can each method see the problem?** An issue counts as seen if every record needed to
spot it is in the context the LLM receives.

| Method | Issues visible | Context per question |
| --- | --- | --- |
| Single EHR (System A only) | 0/30 | ~520 tokens |
| Vector RAG, no linkage | 0/30 | ~300 |
| Linkage + vector RAG (top 15) | 19/30 | ~350 |
| Linkage + whole record to LLM | 30/30 | ~1,530 |
| **GraphRAG** | **30/30** | **~40** |

**Record linkage**

| Linker | Precision | Recall | Effect |
| --- | --- | --- | --- |
| Exact name + DOB | 1.000 | 0.541 | Missed links hid 4 issues |
| Weighted (nicknames, typos, ZIP, phone) | 1.000 | 1.000 | All issues found, no false alarms |
| Loose (surname + DOB) | 0.898 | 0.972 | Merged twins → 2 false bleeding-risk alerts |

### What this means

- **Linkage is the foundation.** Without linking records to people, nothing works. Too strict
  hides problems; too loose invents them.
- **After linking, plain vector search handles one-hop questions** (interactions, allergies)
  but misses patterns spread across many records: refill gaps, and social factors combined
  with lab trends.
- **Dumping the whole record works only while records are small.** Real patients have
  hundreds to thousands of entries.
- **GraphRAG's advantage is a small, explicit, cited context**, which is what makes it auditable.
- **Caveat:** the same rules planted and detected the issues, on clean data. The 30/30 shows
  the pipeline works end to end, not real-world accuracy. Breaking this circularity is the
  next milestone (see the roadmap).

## Repository structure

```
patient-graphrag/
├── README.md
├── generate_data.py        # synthetic FHIR-like sources + answer key
├── evaluate.py             # experiment: baselines, linkage metrics, results.md
├── ask.py                  # single-patient view, optional LLM summary, diagram
├── pgr/
│   ├── linkage.py          # record linkage (exact / weighted / loose) + evaluation
│   ├── knowledge.py        # normalisation tables, clinical and social rules
│   └── graph.py            # patient graph, GraphRAG local search, context builder
├── data/                   # generated synthetic data (_truth.json = answer key, evaluation only)
├── results/                # generated reports and diagrams
└── docs/
    └── CLAUDE_CODE_PROMPT.md   # full specification for the next version
```

## Roadmap

- [x] Prototype: synthetic sources, linkage, normalisation, patient graph, local search
- [x] Experiment against single-EHR, vector RAG, linkage + vector RAG and whole-record baselines
- [ ] Break circularity: separate truth rules, unseen drug names, risks only in free-text notes
- [ ] Larger, messier data (300+ patients, 10x record volume) to test whole-record scaling
- [ ] Free-text note extraction (rule-based + optional LLM extractor)
- [ ] More risk factors: care gaps, frequent ED use, polypharmacy, conflicting records
- [ ] LLM-in-the-loop evaluation: hallucinated vs supported claims
- [ ] Configurable rules (YAML), unit tests, optional Neo4j export
- [ ] Clinician review of outputs, including alert fatigue

The full specification for the next version is in
[`docs/CLAUDE_CODE_PROMPT.md`](docs/CLAUDE_CODE_PROMPT.md).

## Research background

The design follows lessons from three papers on retrieval-augmented clinical decision support:

1. **Sesen MB, Au Yeung J, Asgari E.** Development and evaluation of Retrieval-Augmented
   Generation (RAG) and GraphRAG for guideline-based clinical decision support in chronic
   kidney disease. *BMJ Digital Health & AI* 2026;2:e000041.
   [doi:10.1136/bmjdh-2026-000041](https://doi.org/10.1136/bmjdh-2026-000041)
   *Retrieval improved correctness; GraphRAG improved patient specificity but not correctness.
   Lessons: normalise entities, detect out-of-scope queries, route maths to tools, watch hub bias.*
2. **Madrid-García A, et al.** Optimizing the clinical application of rheumatology guidelines
   using large language models: a RAG framework integrating EULAR and ACR recommendations.
   *medRxiv* 2025 (preprint).
   [doi:10.1101/2025.04.10.25325588](https://doi.org/10.1101/2025.04.10.25325588)
   *A strong vector-RAG baseline: hybrid search, similarity threshold, short cited answers.*
3. **Evangelista E, et al.** Developing a GraphRAG-enabled local-LLM for gestational diabetes
   mellitus. *medRxiv* 2025 (preprint).
   [doi:10.1101/2025.04.28.25326568](https://doi.org/10.1101/2025.04.28.25326568)
   *A literature → knowledge graph → LLM pipeline (Neo4j); evaluation methods to avoid.*

## Toward real-world use

This prototype uses synthetic data only. A real deployment would need:

- **Data access:** a statewide health information exchange (in Ohio, CliniSync) and payer
  FHIR APIs (CMS Patient Access and Provider Access APIs).
- **Governance:** IRB approval, data use agreements and HIPAA safeguards. Real patient data
  must never be committed to this repository.
- **Real terminologies and knowledge:** RxNorm/RxClass, ICD-10-CM, SNOMED CT, a licensed
  drug-interaction database, and area-level data such as the CDC/ATSDR Social Vulnerability
  Index or the Area Deprivation Index.
- **Clinical validation:** review by clinicians, measuring missed issues, false alarms and
  usefulness.

## License

TBD. Confirm with your research supervisor and your university's policy before choosing one
(MIT is a common default for research code).

## Acknowledgements

Research conducted under the supervision of [Professor Name], [Department / University].
