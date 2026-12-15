from __future__ import annotations


DRUG_SYNONYMS = [
    "medication",
    "medicine",
    "agent",
    "compound",
    "drug therapy",
    "pharmacotherapy",
]

ENTITY_TYPES = [
    {
        "name": "Drug",
        "description": "A drug, biologic, or named pharmacologic agent.",
        "synonyms": DRUG_SYNONYMS,
    },
    {
        "name": "Enzyme",
        "description": "An enzyme, transporter, or metabolic pathway named in the text.",
        "synonyms": ["cytochrome", "transporter", "metabolic pathway"],
    },
    {
        "name": "Condition",
        "description": "A disease, syndrome, symptom, or clinical condition.",
        "synonyms": ["disease", "disorder", "illness"],
    },
    {
        "name": "Biomarker",
        "description": "A measured laboratory value, biomarker, or physiologic measure.",
        "synonyms": ["lab value", "laboratory measure", "marker"],
    },
    {
        "name": "Outcome",
        "description": "A clinical outcome such as mortality, response, or adverse events.",
        "synonyms": ["endpoint", "result", "clinical outcome"],
    },
    {
        "name": "Intervention",
        "description": "A procedure, program, device, or non-drug intervention.",
        "synonyms": ["procedure", "treatment strategy", "program"],
    },
    {
        "name": "Guideline",
        "description": "A named guideline, recommendation, or consensus statement.",
        "synonyms": ["recommendation", "consensus"],
    },
    {
        "name": "Concept",
        "description": "A named clinical concept that does not fit a narrower type.",
        "synonyms": ["topic", "term"],
    },
]

ALL_TYPES = [item["name"] for item in ENTITY_TYPES]
CLINICAL_TYPES = [
    "Drug",
    "Enzyme",
    "Condition",
    "Biomarker",
    "Outcome",
    "Intervention",
]


def _both(*types: str) -> dict[str, list[str]]:
    return {"types": list(types)}


RELATION_TYPES = [
    {
        "type": "INHIBITS",
        "description": "The drug inhibits the enzyme or transporter.",
        "from": _both("Drug"),
        "to": _both("Enzyme"),
    },
    {
        "type": "METABOLIZED_BY",
        "description": "The drug is metabolized or cleared by the enzyme.",
        "from": _both("Drug"),
        "to": _both("Enzyme"),
    },
    {
        "type": "INTERACTS_WITH",
        "description": "A pharmacokinetic or pharmacodynamic interaction.",
        "from": _both("Drug", "Enzyme"),
        "to": _both("Drug", "Enzyme"),
    },
    {
        "type": "TREATS",
        "description": "The drug or intervention treats the condition.",
        "from": _both("Drug", "Intervention"),
        "to": _both("Condition", "Outcome"),
    },
    {
        "type": "AFFECTS",
        "description": "The agent changes a biomarker or clinical outcome.",
        "from": _both("Drug", "Intervention", "Condition"),
        "to": _both("Biomarker", "Outcome", "Condition"),
    },
    {
        "type": "ASSOCIATED_WITH",
        "description": "A measured association between two clinical concepts.",
        "from": _both(*ALL_TYPES),
        "to": _both(*ALL_TYPES),
    },
    {
        "type": "CONTRAINDICATED_WITH",
        "description": "The drug should not be used with the other drug or condition.",
        "from": _both("Drug"),
        "to": _both("Drug", "Condition"),
    },
    {
        "type": "CO_OCCURS_WITH",
        "description": "The concepts co-occur in the same clinical statement.",
        "from": _both(*ALL_TYPES),
        "to": _both(*ALL_TYPES),
    },
    {
        "type": "RECOMMENDS",
        "description": "A guideline recommends the drug or intervention for the condition.",
        "from": {"types": ["Guideline"], "max_count": 1},
        "to": _both("Drug", "Intervention", "Condition"),
    },
]


SCHEMA = {
    "name": "verimed-clinical",
    "version": "1.0.0",
    "entities": ENTITY_TYPES,
    "relations": RELATION_TYPES,
}

