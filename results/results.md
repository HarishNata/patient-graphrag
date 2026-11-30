# Results: is GraphRAG worth it for fragmented patient records?

## Record linkage

| Linker | Precision | Recall | False merges | Missed links |
| --- | --- | --- | --- | --- |
| exact | 1.000 | 0.541 | 0 | 50 |
| weighted | 1.000 | 1.000 | 0 | 0 |
| loose | 0.898 | 0.972 | 12 | 3 |

## Can the method see each planted issue? (share of issues with all evidence in context)

| Method | ddi | dup | allergy | hidden_dx | adherence | food | All 30 | Context per question (avg tokens) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Single EHR (System A) | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/30 | 523 |
| Vector RAG (no linkage) | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/30 | 304 |
| Linkage + vector RAG | 4/5 | 5/5 | 5/5 | 5/5 | 0/5 | 0/5 | 19/30 | 346 |
| Linked record dump | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 30/30 | 1529 |
| GraphRAG | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 30/30 | 42 |

## GraphRAG flags: correct vs false alarms, by linker

| Linker | Planted issues detected | False alarms | Patients with a false alarm |
| --- | --- | --- | --- |
| exact | 26/30 | 0 | 0 |
| weighted | 30/30 | 0 | 0 |
| loose | 30/30 | 2 | 2 |

False alarms from the loose linker (twins / same-name people merged):
- T001: [ddi] ibuprofen (sources A,B,C) + warfarin (sources B,C): bleeding risk
- T008: [ddi] ibuprofen (sources A,B,C) + warfarin (sources B,C): bleeding risk

## Example GraphRAG context for patient T002 (what the LLM would receive)

```
PATIENT 1: medications across all sources: amlodipine, clarithromycin, simvastatin
FINDING [ddi] clarithromycin (sources C) + simvastatin (sources A,C): myopathy / rhabdomyolysis risk
EVIDENCE:
  [A-00058] System A | Anthony Martin | prescription simvastatin 40 mg on 2026-02-04
  [C-00049] System C | MARTIN, ANTHONY | pharmacy fill SIMVASTATIN TAB 30 days on 2026-01-27
  [C-00059] System C | MARTIN, ANTHONY | pharmacy fill CLARITHROMYCIN TAB 30 days on 2026-04-01
```
