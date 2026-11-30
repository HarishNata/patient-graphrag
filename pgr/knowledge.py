"""Knowledge layer: code normalisation + clinical/social rules.

In production these come from real terminologies and knowledge bases:
  - drug names -> RxNorm ingredients and classes (NLM RxNav / RxClass)
  - diagnoses -> ICD-10-CM / SNOMED CT
  - interactions -> a licensed drug-interaction knowledge base
  - social risk -> ICD-10-CM Z codes (Z55-Z65) and screening tools (e.g. AHC HRSN, PRAPARE)
  - area context -> CDC/ATSDR Social Vulnerability Index or the Area Deprivation Index
Here they are small hand-written tables, enough to exercise the pipeline.
TEACHING DATA ONLY: not a complete or validated interaction list.
"""

# surface name (generic, brand, claims-style) -> (ingredient, class)
DRUGS = {
    "warfarin": ("warfarin", "anticoagulant"), "coumadin": ("warfarin", "anticoagulant"),
    "ibuprofen": ("ibuprofen", "NSAID"), "motrin": ("ibuprofen", "NSAID"), "advil": ("ibuprofen", "NSAID"),
    "naproxen": ("naproxen", "NSAID"), "aleve": ("naproxen", "NSAID"),
    "lisinopril": ("lisinopril", "ACE inhibitor"), "zestril": ("lisinopril", "ACE inhibitor"),
    "enalapril": ("enalapril", "ACE inhibitor"), "vasotec": ("enalapril", "ACE inhibitor"),
    "spironolactone": ("spironolactone", "potassium-sparing diuretic"),
    "aldactone": ("spironolactone", "potassium-sparing diuretic"),
    "simvastatin": ("simvastatin", "statin"), "zocor": ("simvastatin", "statin"),
    "clarithromycin": ("clarithromycin", "macrolide antibiotic"), "biaxin": ("clarithromycin", "macrolide antibiotic"),
    "sertraline": ("sertraline", "SSRI"), "zoloft": ("sertraline", "SSRI"),
    "tramadol": ("tramadol", "opioid analgesic"), "ultram": ("tramadol", "opioid analgesic"),
    "amoxicillin": ("amoxicillin", "penicillin"), "amoxil": ("amoxicillin", "penicillin"),
    "metformin": ("metformin", "biguanide"), "glucophage": ("metformin", "biguanide"),
    "amlodipine": ("amlodipine", "calcium channel blocker"), "norvasc": ("amlodipine", "calcium channel blocker"),
    "levothyroxine": ("levothyroxine", "thyroid hormone"), "synthroid": ("levothyroxine", "thyroid hormone"),
    "omeprazole": ("omeprazole", "proton pump inhibitor"), "prilosec": ("omeprazole", "proton pump inhibitor"),
}

# term found in a diagnosis text or code -> canonical condition
CONDITIONS = {
    "chronic kidney disease": "Chronic kidney disease", "ckd": "Chronic kidney disease", "n18": "Chronic kidney disease",
    "type 2 diabetes": "Type 2 diabetes", "t2dm": "Type 2 diabetes", "e11": "Type 2 diabetes",
    "hypertension": "Hypertension", "i10": "Hypertension",
    "hypothyroidism": "Hypothyroidism", "e03": "Hypothyroidism",
    "gastro-esophageal reflux": "GERD", "gerd": "GERD", "k21": "GERD",
    "atrial fibrillation": "Atrial fibrillation", "i48": "Atrial fibrillation",
    "depression": "Depression", "f32": "Depression",
    "hyperlipidemia": "Hyperlipidemia", "e78": "Hyperlipidemia",
}

# social risk: screening text or Z code -> canonical factor
SDOH = {
    "food insecurity": "Food insecurity", "z59.41": "Food insecurity",
    "transportation": "Transportation insecurity", "z59.82": "Transportation insecurity",
    "financial": "Financial strain", "z59.86": "Financial strain",
    "housing": "Housing instability", "z59.81": "Housing instability",
}

# pairs of (ingredient or class) -> risk
INTERACTIONS = {
    frozenset({"warfarin", "NSAID"}): "bleeding risk",
    frozenset({"ACE inhibitor", "potassium-sparing diuretic"}): "hyperkalaemia risk",
    frozenset({"simvastatin", "clarithromycin"}): "myopathy / rhabdomyolysis risk",
    frozenset({"SSRI", "tramadol"}): "serotonin syndrome / seizure risk",
}

DUPLICATE_CLASSES = {"ACE inhibitor", "statin", "NSAID", "SSRI"}

ALLERGY_CLASSES = {"penicillin": "penicillin", "sulfa": "sulfonamide"}

# condition -> drug class to use with caution, and why
CONDITION_CAUTIONS = {
    ("Chronic kidney disease", "NSAID"): "NSAIDs can worsen kidney function",
}

# social factors that plausibly explain a medication gap
ADHERENCE_BARRIERS = {"Transportation insecurity", "Financial strain", "Housing instability"}
HIGH_DEPRIVATION_DECILE = 8          # area deprivation decile at or above this counts as a barrier
PDC_THRESHOLD = 0.80                 # proportion of days covered; < 0.80 is the usual non-adherence cut-off
A1C_POOR_CONTROL = 8.0


def normalise_drug(text):
    t = text.lower()
    for name, val in DRUGS.items():
        if name in t:
            return val
    return None


def normalise_condition(text):
    t = text.lower()
    for k, v in CONDITIONS.items():
        if k in t:
            return v
    return None


def normalise_sdoh(text):
    t = text.lower()
    for k, v in SDOH.items():
        if k in t:
            return v
    return None
