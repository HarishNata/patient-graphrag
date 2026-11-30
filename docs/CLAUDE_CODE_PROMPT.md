# Build: Patient GraphRAG — a unified, risk-aware patient picture across health systems, claims and social factors

## 1. Context and goal

I am a student doing research with a professor on GraphRAG for clinical decision support. I want to build and **test** a GraphRAG tool to decide whether GraphRAG is worth using for this problem:

> A patient is seen at two different health systems (for example, Ohio State Wexner Medical Center and OhioHealth in Columbus). Each EHR holds only part of the story. The insurer's claims show pharmacy fills and visits to other providers that neither EHR sees. Socioeconomic factors (food insecurity, transportation, financial strain, housing, neighbourhood deprivation) are mostly missing from EHRs, even though they shape how a patient receives care and whether they can take prescribed medicines. Data is lost between systems, so no clinician sees the full patient picture.

The tool must:
1. Link one person's records across two EHRs, payer claims and social/area data.
2. Normalise the data (drug names, diagnosis codes, social-risk codes) into one patient knowledge graph that remembers where every fact came from.
3. Detect **risk factors** that only become visible when sources are combined (clinical, medication, social and utilisation risks; see section 5).
4. Give an LLM a small, cited context so it can explain the findings to a clinician. The LLM explains; deterministic code detects.
5. Include an experiment that compares GraphRAG with simpler baselines and produces an honest verdict on whether GraphRAG adds value.

**Constraints**
- Synthetic data only. No real PHI. Label everything "not for clinical use".
- Must run fully offline with no API key. An LLM call (Anthropic API, `ANTHROPIC_API_KEY`, model from env var `CLAUDE_MODEL`) is optional, and the code must fall back gracefully without it.
- Python 3.10+. Keep dependencies small: `networkx`, `scikit-learn`, `pandas`, `matplotlib`, `pytest`. Optional: `anthropic`, `neo4j`, `sentence-transformers`. Use real embeddings only if they're installed; otherwise use TF-IDF.
- Use generic names in the data ("System A", "System B", "Payer"), not real institution names.

## 2. Research background the design must reflect

These come from three papers I read. Build these lessons in.

- **Sesen et al. 2026 (BMJ Digital Health & AI): RAG vs GraphRAG for CKD guidelines.** Retrieval raised clinician-rated correctness from 70.8% to about 76%, but GraphRAG did not beat vector RAG on correctness. GraphRAG gave much more patient-specific answers, at the cost of longer, less clear output, about 4x the cost and 15–40 s latency. Lessons:
  - Normalise entities ("CKD" vs "chronic kidney disease" split their graph).
  - Detect out-of-scope questions instead of answering silently. Their corpus lacked newer drugs, so retrieval faithfully omitted them.
  - Route maths and risk equations to deterministic tools; LLMs guessed formula coefficients.
  - Watch hub bias: a "super-hub" node dominated retrieval.
  - Keep answers short; length drove the specificity–clarity trade-off.
  - LLM-as-judge disagreed with clinicians on open-ended answers, so it must not replace human review.
- **Madrid-García et al. 2025 (preprint): RAG over 74 rheumatology guidelines.** A strong vector RAG baseline: clean parsing, heading-based chunking, hybrid dense + BM25 search, a similarity threshold, short answers with cited sources.
- **Evangelista et al. 2025 (preprint): GraphRAG with Neo4j for gestational diabetes.** Literature → LLM entity extraction (with synonym merging in the prompt) → Neo4j → local LLM. Its evaluation was weak: BLEU 0.99 with no stated reference, and no same-model baseline. Do **not** evaluate with BLEU/ROUGE. Use evidence recall, detection precision/recall, and false-alarm rates.

## 3. Lessons from a prototype I already built (reproduce, then go further)

If the folder `patient-graphrag/` from my earlier prototype is available, read its README, results and code first and use it as the starting point. Its findings:
- **Record linkage is the foundation.** Exact name + DOB matching missed 46% of links and hid issues. "Loose" surname + DOB matching merged twins and created **false bleeding-risk alerts**. A weighted matcher (nicknames, typos, "Last, First" formats, ZIP, phone, blocking on DOB) got it right.
- **No linkage = no value.** Without linking, neither the single-EHR view nor vector RAG saw any of the 30 planted cross-source issues.
- **After linking, plain vector RAG (top-15) caught 19/30.** It found one-hop issues (interactions, allergies, duplicates) but missed patterns spread across many records: refill gaps needing every fill date, and rising HbA1c combined with food insecurity.
- **Dumping the whole linked record caught 30/30, but only because records were small** (~60 per patient, ~1,500 tokens). GraphRAG's context was about 40x smaller and every claim was cited.
- **The 30/30 was partly circular:** the same rule tables planted and detected the issues, and the data was clean. The new build must break that circularity (section 8).

## 4. Data to generate (synthetic, FHIR R4-shaped JSON)

Write `generate_data.py` (seeded, reproducible, configurable patient count; default 300 patients) that produces:

| File | Contents |
|---|---|
| `data/system_a/*.json` | FHIR-like `Patient`, `Encounter`, `Condition`, `MedicationRequest`, `AllergyIntolerance`, `Observation` (labs, vitals, social-history screening), and optional `DocumentReference` free-text notes |
| `data/system_b/*.json` | Same resource types, but a different registration style and local code habits |
| `data/payer/*.json` | `Coverage` (member), pharmacy claims (drug, NDC-like string, fill date, days supply, patient cost), and professional/institutional claims (ICD-10 dx, place of service: office, ED, inpatient, urgent care, community health centre) |
| `data/area/area.csv` | ZIP or census tract → deprivation decile, social vulnerability score, distance to nearest pharmacy, public-transit access. Synthetic values shaped like the CDC/ATSDR SVI and the Area Deprivation Index |
| `data/_truth/*.json` | Answer key: true identities, planted risks with their evidence record ids. **Only the evaluation code may read this.** |

**Realistic messiness to inject**
- **Identity:** nicknames (Kate/Katherine), hyphenated or misspelt surnames, "Last, First" vs "First Last", uppercase in claims, MM/DD/YYYY vs ISO dates, missing phones, address moves.
- **Lookalikes:** same name with a different DOB; twins sharing surname, DOB, address and phone. Give lookalikes medications that would create false alerts if they were wrongly merged.
- **Codes:** brand vs generic vs claims-style drug strings ("Coumadin", "warfarin", "WARFARIN 5 MG TAB"); diagnoses as free text in one system and ICD-10 codes in the other.
- **Coverage gaps:** some patients use only one health system; some prescriptions appear only as pharmacy claims from outside prescribers; some social risks appear only as Z codes on a community-health-centre claim.
- **Free-text notes** that mention social needs not coded anywhere (e.g. "pt reports skipping meds due to cost").
- **Background volume:** routine vitals, visits and labs, enough that whole-record dumps become large (target several hundred records for some patients). Add a scale option to test 10x volume.
- **Noise and stale data:** discontinued medications, old resolved problems, duplicate records within one system.

## 5. Risk factors to model (configurable rules in YAML/JSON, not hard-coded)

Each rule has: id, category, description, required evidence types, logic, severity, and a plain-language explanation template. Mark all clinical content as illustrative teaching data that must be checked against licensed sources before any real use.

**A. Medication safety (cross-source)**
- Drug–drug interactions across prescribers (e.g. warfarin + NSAID → bleeding; ACE inhibitor + potassium-sparing diuretic → hyperkalaemia; simvastatin + clarithromycin → myopathy; SSRI + tramadol → serotonin syndrome).
- Therapeutic duplication: same class, different ingredients, different prescribers.
- Allergy conflicts: allergy recorded in one system, cross-reactive drug prescribed in another.
- Drug–condition cautions where the diagnosis lives elsewhere (e.g. CKD + NSAID).
- Polypharmacy: count of active ingredients across all sources above a threshold.

**B. Adherence and access (claims + social)**
- Proportion of days covered (PDC) < 0.80 from pharmacy claims for a chronic medication.
- Prescribed but never filled (primary non-adherence).
- Explain gaps using linked barriers: transportation insecurity, financial strain or high patient cost-share, housing instability, long pharmacy distance, high area deprivation.

**C. Social determinants of health**
- From screening Observations, ICD-10-CM Z codes (Z55–Z65 range; e.g. food insecurity, transportation insecurity, financial insecurity, housing instability; verify exact codes against the current ICD-10-CM release), free-text notes, and area-level data.
- Combined risks, e.g. diabetes + rising HbA1c + food insecurity.

**D. Care gaps and utilisation**
- Labs overdue for a known condition (e.g. no HbA1c in 6+ months for diabetes).
- Frequent ED use visible only in claims (e.g. ≥3 ED visits in 6 months at any facility).
- Fragmented care: active prescribers at multiple systems with no shared medication list.

**E. Data-quality risks** (surface them; don't hide them)
- Conflicting facts across sources (allergy present in A but "no known allergies" in B; different doses of the same drug).
- Low-confidence identity links that are shown to the user instead of silently merged.

## 6. Architecture to build

```
sources → (1) ingest/parse → (2) record linkage (MPI) → (3) normalisation → (4) patient knowledge graph
        → (5) risk engine + GraphRAG local search → (6) cited context → (7) optional LLM explanation → (8) evaluation
```

1. **Ingest** (`pgr/ingest.py`): load each source into a common internal record model: id, source, resource type, patient ref, date, raw text, codes.
2. **Record linkage** (`pgr/linkage.py`): blocking on DOB (plus a phonetic surname key), nickname table, string similarity, field weights, and a match threshold. Configurable linkers: `exact`, `weighted`, `loose`, and a probabilistic Fellegi–Sunter variant if time allows. Output clusters plus a confidence score per link. Report pairwise precision/recall/F1, false merges and missed links.
3. **Normalisation** (`pgr/normalise.py`, tables in `knowledge/`): drug string → ingredient + class (RxNorm-style), diagnosis text/ICD-10 → canonical condition, screening answers / Z codes / note phrases → social factor. Free-text notes go through an extractor interface with two implementations: a rule/lexicon extractor (default, offline) and an LLM extractor (optional) with a strict JSON schema and synonym merging in the prompt. Log every unmapped string.
4. **Patient knowledge graph** (`pgr/graph.py`): use networkx by default, with an optional Neo4j exporter and Cypher examples.
   - **Patient layer:** `Patient -[PRESCRIBED|FILLED|DIAGNOSED|ALLERGIC_TO|SCREENED|LAB|VISITED|LIVES_IN|NOTED]-> Entity`. Every edge carries source, record id, date and value.
   - **Knowledge layer:** `Drug-[IS_A]->Class`, `INTERACTS`, `CROSS_REACTS`, `CAUTION`, `SocialFactor-[BARRIER_TO]->Adherence`, `Condition-[REQUIRES_MONITORING]->Lab`, and so on.
5. **Risk engine + GraphRAG local search** (`pgr/retrieve.py`, `pgr/rules.py`): start at the patient node and find paths patient → knowledge layer → patient that match rules. Each finding returns rule id, severity, explanation, evidence record ids and sources involved. Also support free-form questions: map question concepts to graph nodes, run personalised PageRank from patient + question concepts (with hub-degree correction), and return the top facts plus relevant findings. If no question concept maps to the graph, answer "out of scope" rather than guessing.
6. **Context builder:** a patient header (active meds across all sources), the findings, then only the evidence records, each tagged `[record id] Source | date | fact`. Report token count.
7. **LLM layer** (`pgr/llm.py`): a system prompt that says to use only the context, cite record ids on every claim, keep it to 5 bullets max plus one "what to ask the patient" line, and never invent facts. Offline fallback is a deterministic template. Separate prompts for a clinician summary and a care-coordinator/social-worker view.
8. **Interfaces:**
   - CLI `ask.py <patient name or id> [--question "..."] [--draw]`, with a patient diagram where edges are labelled by source and findings are highlighted.
   - `evaluate.py`.
   - Optional: a small Streamlit or static HTML viewer if installed.

## 7. Baselines to compare (same patients, same questions)

1. **Single EHR:** everything System A has on the patient (today's view).
2. **Vector RAG, no linkage:** top-k records from the pooled corpus, using the patient's name and question as the query.
3. **Linkage + vector RAG:** top-k within the linked person's records. Use hybrid BM25 + embeddings if available, and light stemming for TF-IDF. This is the **real competitor**. Report several k values (10, 15, 25, 40).
4. **Linkage + whole record:** dump every linked record into the context.
5. **GraphRAG** (this tool), plus ablations: no normalisation, no hub correction, each linker.

## 8. Evaluation (`evaluate.py` → `results/results.md` + CSVs + charts)

- **Linkage:** precision, recall, F1, false merges, missed links per linker.
- **Evidence recall:** share of planted risks whose evidence records are all in each method's context, by risk type and overall.
- **Detection** (GraphRAG and an optional LLM over each baseline's context): precision, recall, false alarms per patient, and alerts on control patients with no planted risk.
- **Context size** in tokens, and how it grows as record volume scales 1x → 10x. This tests whether whole-record dumping stops being viable.
- **Break circularity:**
  - Generate planted risks from a separate "truth" rule set and vocabulary that the detector does not share verbatim: some unseen brand names, some risks expressed only in free text.
  - Hold out a test split.
  - Report how many risks the detector misses because of unmapped terms.
- **Optional LLM-in-the-loop** (only if an API key is present): for each method, give the LLM the context and ask for risks. Score its answers against the answer key, and report hallucinated risks (claims with no supporting record).
- **Cost/latency estimate** per patient for each method.
- **Verdict section:** a plain-language "Is GraphRAG worth it?" that says which component (linkage, normalisation, knowledge rules, graph retrieval, LLM) contributed what. State limitations honestly.

## 9. Project structure

```
patient-graphrag/
  README.md                 # problem, architecture diagram, how to run, results, verdict, limitations
  pyproject.toml / requirements.txt
  generate_data.py
  evaluate.py
  ask.py
  knowledge/                # drugs.csv, conditions.csv, sdoh.csv, interactions.yaml, rules.yaml (illustrative)
  pgr/  ingest.py linkage.py normalise.py extract.py graph.py rules.py retrieve.py context.py llm.py viz.py
  data/ (generated)         results/ (generated)
  tests/                    # pytest: linkage cases (nicknames, twins), normalisation, each rule, PDC maths, out-of-scope
```

## 10. Working plan for you (Claude Code)

1. Read section 3's prototype if present. Propose the final module layout and rule schema briefly, then start building. Don't wait for approval unless something in this spec contradicts itself.
2. Build the generator and answer key first, and print summary stats.
3. Build linkage with tests, including the twin trap. Show linkage metrics.
4. Build normalisation + extractor with tests, and log unmapped terms.
5. Build the graph, rules and local search. Show one patient end to end with `ask.py`.
6. Build the baselines and evaluation, then run the scale test.
7. Write the README with the results tables, the patient diagram and the verdict.
8. Run `pytest` and the full pipeline from a clean checkout before finishing. Every number in the README must come from the latest `evaluate.py` run.

## 11. Acceptance criteria

- `python generate_data.py && python evaluate.py && python ask.py <id> --draw` runs offline, with no errors, in under 2 minutes at default size.
- `pytest` passes.
- Every finding cites record ids and sources. No uncited claims in LLM output.
- Results include all baselines, ablations, linkage metrics, context-size scaling, and a circularity-aware detection score.
- The README states clearly: synthetic data, illustrative clinical rules, not for clinical use, and what real deployment would need. That means:
  - Data access via Ohio's HIE (CliniSync) or payer FHIR APIs (CMS Patient Access / Provider Access).
  - IRB approval, data use agreements and HIPAA safeguards.
  - Real terminologies: RxNorm, ICD-10-CM, SNOMED CT, and a licensed interaction database.
  - Clinician evaluation, including alert fatigue.

## 12. Stretch goals (only after everything above works)

- Neo4j export with example Cypher queries for each rule.
- Synthea-generated FHIR patients as an alternative data source.
- A Streamlit app: search a patient, see the linked identities, findings, evidence and graph.
- Temporal reasoning: only flag interactions when the two drugs' fill periods overlap.
- Fairness check: compare alert rates across area-deprivation deciles.
