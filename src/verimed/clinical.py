from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

from selfgraph import (
    EntityInput,
    EvidenceInput,
    Extraction,
    RelationInput,
    entity_id,
)

from .schema import CLINICAL_TYPES


def _terms(raw: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in raw.split(","):
        term = " ".join(item.strip().split())
        key = term.lower()
        if term and key not in seen:
            seen.add(key)
            out.append(term)
    return out


DRUGS = _terms(
    """
acetaminophen, paracetamol, aspirin, ibuprofen, naproxen, indomethacin, diclofenac,
meloxicam, celecoxib, ketorolac, ketoprofen, piroxicam, warfarin, heparin, enoxaparin,
apixaban, rivaroxaban, dabigatran, edoxaban, clopidogrel, prasugrel, ticagrelor,
dipyridamole, fluconazole, ketoconazole, itraconazole, voriconazole, posaconazole,
metronidazole, clarithromycin, erythromycin, azithromycin, rifampin, rifampicin,
phenytoin, carbamazepine, oxcarbazepine, valproate, valproic acid, lamotrigine,
levetiracetam, lithium, digoxin, amiodarone, dronedarone, verapamil, diltiazem,
nifedipine, amlodipine, felodipine, metoprolol, atenolol, propranolol, carvedilol,
bisoprolol, labetalol, lisinopril, enalapril, captopril, ramipril, losartan, valsartan,
candesartan, olmesartan, spironolactone, eplerenone, furosemide, bumetanide,
hydrochlorothiazide, chlorthalidone, atorvastatin, simvastatin, rosuvastatin,
pravastatin, lovastatin, ezetimibe, metformin, glipizide, glyburide, glimepiride,
insulin, sitagliptin, saxagliptin, linagliptin, empagliflozin, dapagliflozin,
canagliflozin, pioglitazone, semaglutide, liraglutide, dulaglutide, exenatide,
omeprazole, pantoprazole, lansoprazole, esomeprazole, ranitidine, famotidine,
ondansetron, granisetron, metoclopramide, domperidone, sertraline, fluoxetine,
paroxetine, citalopram, escitalopram, venlafaxine, desvenlafaxine, duloxetine,
bupropion, mirtazapine, trazodone, amitriptyline, nortriptyline, alprazolam,
diazepam, lorazepam, clonazepam, midazolam, zolpidem, zopiclone, morphine,
oxycodone, hydrocodone, fentanyl, tramadol, codeine, methadone, buprenorphine,
naloxone, naltrexone, prednisone, prednisolone, dexamethasone, hydrocortisone,
methylprednisolone, budesonide, fluticasone, methotrexate, azathioprine,
cyclosporine, tacrolimus, mycophenolate, sirolimus, hydroxychloroquine, chloroquine,
sulfasalazine, leflunomide, infliximab, adalimumab, etanercept, certolizumab,
rituximab, tocilizumab, abatacept, trastuzumab, pertuzumab, bevacizumab,
pembrolizumab, nivolumab, ipilimumab, atezolizumab, imatinib, erlotinib, gefitinib,
osimertinib, tamoxifen, letrozole, anastrozole, exemestane, capecitabine,
fluorouracil, gemcitabine, cisplatin, carboplatin, oxaliplatin, paclitaxel,
docetaxel, doxorubicin, epirubicin, cyclophosphamide, vincristine, bleomycin,
levothyroxine, methimazole, propylthiouracil, albuterol, salbutamol, salmeterol,
formoterol, montelukast, theophylline, amoxicillin, ampicillin, penicillin,
piperacillin, cephalexin, ceftriaxone, cefazolin, cefepime, meropenem, ertapenem,
ciprofloxacin, levofloxacin, moxifloxacin, doxycycline, tetracycline, minocycline,
vancomycin, gentamicin, tobramycin, amikacin, linezolid, clindamycin, trimethoprim,
sulfamethoxazole, nitrofurantoin, acyclovir, valacyclovir, ganciclovir, oseltamivir,
zanamivir, remdesivir, ritonavir, lopinavir, efavirenz, tenofovir, emtricitabine,
dolutegravir, nevirapine, zidovudine, lamivudine, abacavir, interferon,
ivermectin, dexmedetomidine, propofol, ketamine, lidocaine, bupivacaine,
epinephrine, norepinephrine, dopamine, dobutamine, vasopressin, nitroglycerin,
nitroprusside, hydralazine, minoxidil, clonidine, methyldopa, hydromorphone,
meperidine, allopurinol, colchicine, febuxostat, probenecid, tamsulosin,
finasteride, dutasteride, sildenafil, tadalafil, oxybutynin, tolterodine,
estrogen, progesterone, testosterone, raloxifene, alendronate, risedronate,
calcium, vitamin d, vitamin b12, folic acid, iron, zinc, magnesium, potassium,
statins, antibiotics, anticoagulants, antiplatelets, nsaids, ace inhibitors,
beta blockers, calcium channel blockers, diuretics, corticosteroids,
immunosuppressants, chemotherapy, antidepressants, antipsychotics, opioids,
benzodiazepines, proton pump inhibitors, ssris, anticoagulation, antiplatelet,
antihypertensive, antihypertensives, hypoglycemic, vasopressors, inotropes,
"""
)

CONDITIONS = _terms(
    """
diabetes, type 1 diabetes, type 2 diabetes, gestational diabetes, prediabetes,
hypertension, cardiovascular disease, heart failure, myocardial infarction,
stroke, cancer, breast cancer, lung cancer, colorectal cancer, prostate cancer,
pancreatic cancer, gastric cancer, liver cancer, cervical cancer, ovarian cancer,
melanoma, leukemia, lymphoma, multiple myeloma, asthma, copd, pneumonia,
tuberculosis, hiv, aids, hepatitis, hepatitis b, hepatitis c, cirrhosis,
kidney disease, chronic kidney disease, renal failure, acute kidney injury,
liver disease, fatty liver disease, obesity, depression, anxiety, schizophrenia,
bipolar disorder, alzheimer's disease, dementia, parkinson's disease, epilepsy,
multiple sclerosis, rheumatoid arthritis, osteoarthritis, osteoporosis, lupus,
sepsis, infection, common cold, cold, rhinovirus, anemia, thrombocytopenia, hyperlipidemia, metabolic syndrome,
sleep apnea, atrial fibrillation, coronary artery disease, peripheral artery disease,
pulmonary embolism, deep vein thrombosis, covid-19, influenza, malaria, dengue,
chronic obstructive pulmonary disease, acute respiratory distress syndrome, ards,
delirium, frailty, sarcopenia, malnutrition, dehydration, pain, chronic pain,
postoperative pain, nausea, vomiting, diarrhea, constipation, fever, fatigue,
hyponatremia, hyperkalemia, hypoglycemia, hyperglycemia, ketoacidosis, shock,
respiratory failure, kidney injury, liver injury, bleeding, hemorrhage, thrombosis,
arrhythmia, tachycardia, bradycardia, heart attack, cardiac arrest, stroke,
""",
)

BIOMARKERS = _terms(
    """
hba1c, glycated hemoglobin, hemoglobin, haematocrit, hematocrit, ldl, ldl cholesterol,
hdl, hdl cholesterol, triglycerides, cholesterol, total cholesterol, crp,
c-reactive protein, il-6, interleukin-6, tnf-alpha, tnf, psa, creatinine, egfr,
bnp, nt-probnp, troponin, glucose, blood glucose, fasting glucose, insulin, bmi,
body mass index, blood pressure, systolic blood pressure, diastolic blood pressure,
heart rate, viral load, cd4, cd4 count, platelet count, white blood cell count,
leukocyte count, c-reactive protein, d-dimer, inr, prothrombin time, albumin,
bilirubin, alt, ast, lactate, oxygen saturation, spo2, fev1, glomerular filtration rate,
""",
)

OUTCOMES = _terms(
    """
mortality, all-cause mortality, morbidity, survival, overall survival,
progression-free survival, recurrence, recurrence rate, remission, response,
response rate, treatment response, adverse events, adverse effects, side effects,
complications, infection rate, hospitalization, readmission, quality of life,
pain score, functional status, efficacy, safety, treatment failure, relapse,
bleeding, major bleeding, stroke, myocardial infarction, death, length of stay,
icu admission, mechanical ventilation, extubation, hypoglycemia, weight loss,
weight gain, symptom improvement, symptom severity, disease progression,
""",
)

INTERVENTIONS = _terms(
    """
surgery, transplantation, vaccination, vaccination program, exercise, exercise program,
diet, dietary intervention, physical therapy, rehabilitation, radiotherapy,
chemotherapy, dialysis, transfusion, screening, counseling, education,
lifestyle intervention, behavioral intervention, cognitive behavioral therapy,
telemedicine, remote monitoring, catheter, stent, pacemaker, mechanical ventilation,
oxygen therapy, fluid resuscitation, intensive care, primary care, self-management,
vaccine, vaccines, immunization, cold chain, vaccine storage,
""",
)

CONCEPTS_EXTRA = _terms(
    """
controlled trial, randomized controlled trial, systematic review, meta-analysis,
cohort study, case-control study, cross-sectional study, clinical trial,
""",
)

GAZETTEER: dict[str, list[str]] = {
    "Drug": DRUGS,
    "Condition": CONDITIONS,
    "Biomarker": BIOMARKERS,
    "Outcome": OUTCOMES,
    "Intervention": INTERVENTIONS,
    "Concept": CONCEPTS_EXTRA,
}

STOP_TERMS = {
    "patient",
    "patients",
    "participants",
    "subjects",
    "study",
    "studies",
    "group",
    "groups",
    "results",
    "result",
    "conclusion",
    "conclusions",
    "objective",
    "objectives",
    "methods",
    "method",
    "background",
    "purpose",
    "aim",
    "aims",
    "design",
    "setting",
    "intervention",
    "comparison",
    "outcome",
    "outcomes",
    "data",
    "analysis",
    "analyses",
    "significant",
    "significantly",
    "associated",
    "association",
    "effect",
    "effects",
    "risk",
    "risks",
    "rate",
    "rates",
    "years",
    "year",
    "month",
    "months",
    "week",
    "weeks",
    "day",
    "days",
    "level",
    "levels",
    "change",
    "changes",
    "difference",
    "differences",
    "increase",
    "decrease",
    "reduction",
    "improvement",
    "use",
    "users",
    "therapy",
    "treatment",
    "treatments",
    "care",
    "health",
    "clinical",
    "versus",
    "compared",
    "comparison",
    "who",
    "what",
    "when",
    "where",
    "which",
    "whether",
    "does",
    "did",
    "is",
    "are",
    "was",
    "were",
    "can",
    "could",
    "should",
    "would",
    "may",
    "might",
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "these",
    "those",
    "among",
    "between",
    "after",
    "before",
    "during",
    "into",
    "more",
    "less",
    "than",
    "also",
    "only",
    "not",
    "non",
    "all",
    "any",
    "both",
    "each",
    "other",
    "such",
    "their",
    "there",
    "they",
    "its",
    "our",
    "we",
    "you",
    "your",
    "has",
    "have",
    "had",
    "been",
    "being",
    "does",
    "do",
    "how",
    "why",
    "role",
    "impact",
    "impacts",
    "association",
}

NEGATIVE_CUES = [
    r"\bno significant\b",
    r"\bnot significant\b",
    r"\bnon-?significant\b",
    r"\bno difference\b",
    r"\bdid not differ\b",
    r"\bnot differ\b",
    r"\bno association\b",
    r"\bnot associated\b",
    r"\bdid not\b",
    r"\bwas not\b",
    r"\bwere not\b",
    r"\bno benefit\b",
    r"\bno improvement\b",
    r"\bno reduction\b",
    r"\bno effect\b",
    r"\bineffective\b",
    r"\bnot effective\b",
    r"\bnot recommended\b",
    r"\bnot superior\b",
    r"\bfailed to\b",
    r"\bno evidence\b",
    r"\bwithout benefit\b",
    r"\bcomparable\b",
    r"\bsimilar between\b",
    r"\bneither\b",
]

POSITIVE_CUES = [
    r"\bsignificant(?:ly)?\b",
    r"\bimproved\b",
    r"\bimprovement\b",
    r"\breduced\b",
    r"\breduction\b",
    r"\blower\b",
    r"\bdecreased\b",
    r"\bhigher\b",
    r"\bincreased\b",
    r"\beffective\b",
    r"\befficacy\b",
    r"\bbeneficial\b",
    r"\bbenefit\b",
    r"\bbetter\b",
    r"\bsuperior\b",
    r"\bassociated with\b",
    r"\bpredict(?:ed|or|s)?\b",
    r"\bsupport(?:ed|s)?\b",
    r"\bfavor(?:ed|s|able)?\b",
    r"\bprotective\b",
    r"\bimproves\b",
    r"\breduces\b",
]

UNCERTAIN_CUES = [
    r"\bmay\b",
    r"\bmight\b",
    r"\bpossibly\b",
    r"\bpotential(?:ly)?\b",
    r"\bunclear\b",
    r"\buncertain\b",
    r"\blimited\b",
    r"\btrend\b",
    r"\bsuggest(?:s|ed|ive)?\b",
    r"\bfurther (?:research|studies|work)\b",
    r"\bmixed\b",
    r"\bnot conclusive\b",
    r"\bwarrant(?:s|ed)?\b",
    r"\bpreliminary\b",
]

HARM_OUTCOMES = re.compile(
    r"\b(mortality|death|deaths|adverse|complication|complications|infection|"
    r"toxicity|bleeding|hemorrhage|risk|failure|readmission|hospitalization)\b",
    re.I,
)
BENEFIT_OUTCOMES = re.compile(
    r"\b(survival|efficacy|response|function|quality of life|benefit|improvement|"
    r"remission|recovery|adherence)\b",
    re.I,
)
INCREASE = re.compile(r"\b(increase|increased|increasing|higher|elevated|raise|raised)\b", re.I)
DECREASE = re.compile(r"\b(decrease|decreased|decreasing|lower|reduced|reduction|decline)\b", re.I)

ENZYME_RE = re.compile(
    r"\b(?:CYP|cys|UGT|SULT|NAT|GST|CES)\s?\d+[A-Z]?\d*\b|\bP-?gp\b|\bBCRP\b|"
    r"\bOATP\s?\d*[A-Z]?\d*\b|\bCOX-?[12]\b|\bACE\b|\bMAO-?[AB]\b|\bCYP2C9\b",
    re.I,
)

DRUG_SUFFIX_RE = re.compile(
    r"\b[a-z]{4,}(?:mab|nib|pril|sartan|statin|mycin|cillin|azole|vir|oxacin|"
    r"azepam|azolam|oxetine|triptan|gliptin|gliflozin|glutide|parin|xaban|gatran|"
    r"dipine|olol|tidine|prazole|setron|faxine|promine|terol|lukast|thiazide)\b",
    re.I,
)

CONDITION_SUFFIX_RE = re.compile(
    r"\b[a-z]{4,}(?:itis|osis|emia|aemia|oma|pathy|plegia|paresis|syndrome)\b", re.I
)
CONDITION_FALSE = {
    "analysis",
    "diagnosis",
    "prognosis",
    "osmosis",
    "fibrosis",
    "necrosis",
    "apoptosis",
    "hemostasis",
    "homeostasis",
}

CAPS_PHRASE_RE = re.compile(
    r"\b(?:[A-Z][a-z]{2,}|[A-Z]{2,})(?:\s+(?:[A-Z][a-z]{2,}|[A-Z]{2,})){0,3}\b"
)


@dataclass(frozen=True)
class EntityTerm:
    type: str
    name: str
    canonical: str
    id: str


@dataclass
class Mention:
    start: int
    end: int
    text: str
    type: str
    term: EntityTerm


@dataclass
class Polarity:
    label: str
    positive: int = 0
    negative: int = 0
    uncertain: int = 0
    cues: list[str] = field(default_factory=list)

    @property
    def score(self) -> int:
        return self.positive - self.negative


@dataclass
class ClinicalDocument:
    text: str
    sentences: list[str]
    entities: list[EntityTerm]
    extraction: Extraction
    relation_count: int
    polarity: list[Polarity]


TYPE_PRIORITY = {
    "Drug": 0,
    "Enzyme": 1,
    "Condition": 2,
    "Biomarker": 3,
    "Outcome": 4,
    "Intervention": 5,
    "Guideline": 6,
    "Concept": 7,
}


def _clean(text: str) -> str:
    return " ".join(text.split()).strip(" .,;:!?()[]{}<>\"'")


def _canonical(text: str) -> str:
    text = _clean(text).lower()
    text = re.sub(r"[\u2013\u2014]", "-", text)
    text = re.sub(r"\s+", " ", text)
    if text.endswith("'s"):
        text = text[:-2]
    return text


def _display(text: str) -> str:
    text = _clean(text)
    if not text:
        return text
    if text.isupper() and len(text) <= 8:
        return text
    if any(ch.isupper() for ch in text[1:]):
        return text
    return text[0].upper() + text[1:]


def _term(surface: str, type_name: str) -> EntityTerm:
    canonical = _canonical(surface)
    name = _display(surface)
    return EntityTerm(type=type_name, name=name, canonical=canonical, id=entity_id(type_name, name))


def _compile_gazetteer(terms: Iterable[str]) -> re.Pattern[str]:
    ordered = sorted({t for t in terms if t}, key=lambda t: (-len(t), t))
    body = "|".join(re.escape(t).replace(r"\ ", r"\s+") for t in ordered)
    return re.compile(rf"(?<![A-Za-z0-9])(?:{body})(?![A-Za-z0-9])", re.I)


GAZETTEER_RES = {kind: _compile_gazetteer(values) for kind, values in GAZETTEER.items()}

ABBREVIATIONS = {
    "al.",
    "approx.",
    "ca.",
    "dr.",
    "e.g.",
    "fig.",
    "i.e.",
    "mr.",
    "mrs.",
    "no.",
    "vs.",
}


def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text)
    merged: list[str] = []
    for part in raw:
        part = part.strip()
        if not part:
            continue
        if merged:
            previous = merged[-1]
            tail = previous[-12:].lower()
            if any(tail.endswith(abbr) for abbr in ABBREVIATIONS) or len(previous) < 25:
                merged[-1] = f"{previous} {part}"
                continue
        merged.append(part)
    return [s for s in merged if len(s) >= 15]


def _overlaps(mention: Mention, chosen: list[Mention]) -> bool:
    for other in chosen:
        if mention.start < other.end and other.start < mention.end:
            return True
    return False


def _dedupe_mentions(mentions: list[Mention]) -> list[Mention]:
    mentions.sort(key=lambda m: (m.start, -(m.end - m.start), TYPE_PRIORITY.get(m.type, 99)))
    chosen: list[Mention] = []
    for mention in mentions:
        if mention.start == mention.end:
            continue
        if not _overlaps(mention, chosen):
            chosen.append(mention)
    return chosen


def _acronym_ok(term: str) -> bool:
    key = term.lower()
    return key not in STOP_TERMS and len(key) >= 2


def _chunks(values: list[str], size: int) -> list[list[str]]:
    return [values[i : i + size] for i in range(0, len(values), size)]


class ClinicalExtractor:
    """Deterministic biomedical entity and relation extraction for SelfGraph inserts."""

    def __init__(
        self,
        max_entities: int = 24,
        max_relations: int = 40,
        extra_concepts: Iterable[str] | None = None,
    ) -> None:
        self.max_entities = max_entities
        self.max_relations = max_relations
        concepts = sorted(
            {c for c in (extra_concepts or []) if c and c.lower() not in STOP_TERMS},
            key=lambda t: (-len(t), t),
        )
        self._extra_res = [_compile_gazetteer(chunk) for chunk in _chunks(concepts, 400)]

    def mentions(self, sentence: str) -> list[Mention]:
        found: list[Mention] = []
        for kind, pattern in GAZETTEER_RES.items():
            for match in pattern.finditer(sentence):
                surface = _clean(match.group(0))
                if not surface:
                    continue
                found.append(
                    Mention(match.start(), match.end(), surface, kind, _term(surface, kind))
                )
        for match in ENZYME_RE.finditer(sentence):
            surface = _clean(match.group(0))
            if surface:
                found.append(
                    Mention(match.start(), match.end(), surface, "Enzyme", _term(surface, "Enzyme"))
                )
        for match in DRUG_SUFFIX_RE.finditer(sentence):
            surface = _clean(match.group(0))
            if surface.lower() in STOP_TERMS:
                continue
            found.append(Mention(match.start(), match.end(), surface, "Drug", _term(surface, "Drug")))
        for match in CONDITION_SUFFIX_RE.finditer(sentence):
            surface = _clean(match.group(0))
            if surface.lower() in CONDITION_FALSE or surface.lower() in STOP_TERMS:
                continue
            found.append(
                Mention(match.start(), match.end(), surface, "Condition", _term(surface, "Condition"))
            )
        for match in CAPS_PHRASE_RE.finditer(sentence):
            surface = _clean(match.group(0))
            lowered = surface.lower()
            words = lowered.split()
            if not surface or lowered in STOP_TERMS or lowered in CONDITION_FALSE:
                continue
            if len(words) == 1 and (len(surface) < 4 or match.start() <= 2):
                continue
            if len(words) == 1 and not _acronym_ok(surface):
                continue
            found.append(
                Mention(match.start(), match.end(), surface, "Concept", _term(surface, "Concept"))
            )
        for pattern in self._extra_res:
            for match in pattern.finditer(sentence):
                surface = _clean(match.group(0))
                lowered = surface.lower()
                if not surface or lowered in STOP_TERMS or lowered in CONDITION_FALSE:
                    continue
                found.append(
                    Mention(match.start(), match.end(), surface, "Concept", _term(surface, "Concept"))
                )
        return _dedupe_mentions(found)

    def polarity(self, sentence: str) -> Polarity:
        lower = sentence.lower()
        polarity = Polarity(label="neutral")
        for pattern in NEGATIVE_CUES:
            if re.search(pattern, lower):
                polarity.negative += 1
                polarity.cues.append(pattern)
        for pattern in POSITIVE_CUES:
            if re.search(pattern, lower):
                polarity.positive += 1
                polarity.cues.append(pattern)
        for pattern in UNCERTAIN_CUES:
            if re.search(pattern, lower):
                polarity.uncertain += 1
                polarity.cues.append(pattern)
        if polarity.positive and polarity.negative:
            polarity.label = "uncertain"
        elif polarity.negative:
            polarity.label = "negative"
        elif polarity.positive:
            polarity.label = "positive"
        elif polarity.uncertain:
            polarity.label = "uncertain"
        if HARM_OUTCOMES.search(lower):
            if INCREASE.search(lower) and polarity.negative == 0:
                polarity.label = "negative"
                polarity.negative += 1
            elif DECREASE.search(lower) and polarity.positive == 0:
                polarity.label = "positive"
                polarity.positive += 1
        if BENEFIT_OUTCOMES.search(lower):
            if INCREASE.search(lower) and polarity.positive == 0:
                polarity.label = "positive"
                polarity.positive += 1
            elif DECREASE.search(lower) and polarity.negative == 0:
                polarity.label = "negative"
                polarity.negative += 1
        return polarity

    def _relation(
        self,
        first: Mention,
        second: Mention,
        sentence: str,
        polarity: Polarity,
        source_id: str | None,
        event_time: datetime | str | None,
        sentence_index: int,
        sentence_count: int,
    ) -> RelationInput | None:
        a, b = first.term, second.term
        if a.id == b.id:
            return None
        lower = sentence.lower()
        rel_type = "CO_OCCURS_WITH"
        start, end = a, b

        is_drug = lambda t: t.type == "Drug"
        is_enzyme = lambda t: t.type == "Enzyme"
        is_condition = lambda t: t.type == "Condition"
        is_biomarker = lambda t: t.type == "Biomarker"
        is_outcome = lambda t: t.type == "Outcome"
        is_intervention = lambda t: t.type == "Intervention"

        if (is_drug(a) and is_enzyme(b)) or (is_enzyme(a) and is_drug(b)):
            drug = a if is_drug(a) else b
            enzyme = b if is_drug(a) else a
            start, end = drug, enzyme
            if re.search(r"\b(inhibit|inhibits|inhibited|inhibitor|block|blocks|suppress|antagoniz)\b", lower):
                rel_type = "INHIBITS"
            elif re.search(r"\b(metaboliz|metabolized|substrate|clearance|cleared|hydrolyz)\b", lower):
                rel_type = "METABOLIZED_BY"
            elif re.search(r"\b(interact|interaction|coadmin|co-admin|concomitant)\b", lower):
                rel_type = "INTERACTS_WITH"
            else:
                rel_type = "INTERACTS_WITH"
        elif is_drug(a) and is_drug(b):
            if re.search(r"\b(contraindicat|avoid|do not combine|should not be used)\b", lower):
                rel_type = "CONTRAINDICATED_WITH"
            else:
                rel_type = "INTERACTS_WITH"
        elif re.search(r"\b(contraindicat|avoid|do not combine)\b", lower) and (is_drug(a) or is_drug(b)):
            rel_type = "CONTRAINDICATED_WITH"
            start, end = (a, b) if is_drug(a) else (b, a)
        elif (is_drug(a) or is_intervention(a)) and (is_condition(b) or is_outcome(b)):
            start, end = a, b
            rel_type = "TREATS" if re.search(r"\b(treat|treated|treatment|therapy|effective|improve|reduce|lower|decrease|benefit)\b", lower) else "AFFECTS"
        elif (is_drug(b) or is_intervention(b)) and (is_condition(a) or is_outcome(a)):
            start, end = b, a
            rel_type = "TREATS" if re.search(r"\b(treat|treated|treatment|therapy|effective|improve|reduce|lower|decrease|benefit)\b", lower) else "AFFECTS"
        elif (is_condition(a) or is_drug(a) or is_intervention(a)) and (is_biomarker(b) or is_outcome(b)):
            start, end = a, b
            rel_type = "AFFECTS"
        elif (is_condition(b) or is_drug(b) or is_intervention(b)) and (is_biomarker(a) or is_outcome(a)):
            start, end = b, a
            rel_type = "AFFECTS"
        elif is_biomarker(a) or is_biomarker(b) or is_outcome(a) or is_outcome(b):
            rel_type = "ASSOCIATED_WITH"

        properties = {
            "polarity": polarity.label,
            "polarity_score": polarity.score,
            "uncertainty": polarity.uncertain,
            "evidence": sentence,
            "sentence_index": sentence_index,
            "is_conclusion": sentence_index >= max(0, sentence_count - 2),
        }
        if source_id:
            properties["source_id"] = source_id
        evidence = EvidenceInput(
            source_id=source_id or "inline",
            quote=sentence,
            confidence=0.82 if rel_type != "CO_OCCURS_WITH" else 0.55,
        )
        return RelationInput(
            from_entity=start.id,
            type=rel_type,
            to_entity=end.id,
            properties=properties,
            event_time=event_time,
            evidence=[evidence],
        )

    def extract_document(
        self,
        text: str,
        *,
        source_id: str | None = None,
        event_time: datetime | str | None = None,
    ) -> ClinicalDocument:
        sentences = split_sentences(text)
        entities: dict[tuple[str, str], EntityTerm] = {}
        relations: dict[tuple[str, str, str], RelationInput] = {}
        polarities: list[Polarity] = []

        for index, sentence in enumerate(sentences):
            polarity = self.polarity(sentence)
            polarities.append(polarity)
            mentions = self.mentions(sentence)
            for mention in mentions:
                entities.setdefault((mention.term.type, mention.term.canonical), mention.term)
            pairs: list[tuple[Mention, Mention]] = []
            for left, right in zip(mentions, mentions[1:]):
                pairs.append((left, right))
            if len(mentions) > 2:
                pairs.append((mentions[0], mentions[-1]))
            for first, second in pairs:
                relation = self._relation(
                    first,
                    second,
                    sentence,
                    polarity,
                    source_id,
                    event_time,
                    index,
                    len(sentences),
                )
                if relation is None:
                    continue
                key = (relation.from_entity, relation.type, relation.to_entity)
                if key not in relations:
                    relations[key] = relation

        ordered_entities = sorted(
            entities.values(), key=lambda t: (TYPE_PRIORITY.get(t.type, 99), -len(t.name), t.name)
        )[: self.max_entities]
        allowed = {term.id for term in ordered_entities}
        ordered_relations = [
            relation
            for relation in relations.values()
            if relation.from_entity in allowed and relation.to_entity in allowed
        ][: self.max_relations]
        extraction = Extraction(
            entities=[
                EntityInput(id=term.id, name=term.name, type=term.type)
                for term in ordered_entities
            ],
            relations=ordered_relations,
        )
        return ClinicalDocument(
            text=text,
            sentences=sentences,
            entities=ordered_entities,
            extraction=extraction,
            relation_count=len(ordered_relations),
            polarity=polarities,
        )

    def extract_terms(self, question: str) -> list[EntityTerm]:
        terms: dict[tuple[str, str], EntityTerm] = {}
        for sentence in split_sentences(question) or [question]:
            for mention in self.mentions(sentence):
                term = mention.term
                if term.canonical in STOP_TERMS or len(term.canonical) < 3:
                    continue
                if term.type == "Concept" and not (
                    term.name[:1].isupper() or " " in term.name
                ):
                    continue
                terms.setdefault((term.type, term.canonical), term)
        ordered = sorted(
            terms.values(),
            key=lambda t: (
                0 if t.type in CLINICAL_TYPES else 1,
                TYPE_PRIORITY.get(t.type, 99),
                -len(t.name),
            ),
        )
        return ordered[:12]


TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'-]{2,}")

LEXICON_STOP = STOP_TERMS | {
    "mean",
    "median",
    "average",
    "range",
    "score",
    "scores",
    "scale",
    "test",
    "tests",
    "testing",
    "sample",
    "samples",
    "value",
    "values",
    "percent",
    "percentage",
    "number",
    "numbers",
    "total",
    "high",
    "low",
    "higher",
    "lower",
    "increased",
    "decreased",
    "improved",
    "reduced",
    "determine",
    "determined",
    "performed",
    "performing",
    "using",
    "used",
    "found",
    "underwent",
    "included",
    "reported",
    "showed",
    "shown",
    "observed",
    "assessed",
    "evaluated",
    "measured",
    "received",
    "treated",
    "diagnosed",
    "enrolled",
    "identified",
    "related",
    "based",
    "due",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "one",
    "two",
    "first",
    "second",
    "third",
    "last",
    "time",
    "follow",
    "follow-up",
    "baseline",
    "primary",
    "secondary",
    "statistical",
    "statistically",
    "finding",
    "findings",
    "method",
    "methods",
    "objective",
    "objectives",
    "background",
    "conclusion",
    "conclusions",
    "purpose",
    "aim",
    "aims",
    "design",
    "setting",
    "intervention",
    "comparison",
    "comparator",
    "endpoint",
    "endpoints",
}


def build_lexicon(
    texts: Iterable[str],
    *,
    min_df: int = 2,
    max_df_ratio: float = 0.2,
    max_terms: int = 3500,
) -> list[str]:
    """Build a corpus-adapted concept vocabulary from document frequency.

    The vocabulary is based on the corpus, not on gold labels. It lets the graph index
    clinical phrases the hand gazetteer does not know while excluding terms that are too
    rare to retrieve or so common they become hubs.
    """
    texts = list(texts)
    total = max(1, len(texts))
    counts: dict[str, int] = {}
    for text in texts:
        seen: set[str] = set()
        for sentence in split_sentences(text):
            tokens = [t.lower() for t in TOKEN_RE.findall(sentence)]
            for size in (1, 2, 3):
                for index in range(0, len(tokens) - size + 1):
                    words = tokens[index : index + size]
                    if words[0] in LEXICON_STOP or words[-1] in LEXICON_STOP:
                        continue
                    if any(word in LEXICON_STOP for word in words):
                        continue
                    if all(len(word) <= 3 for word in words):
                        continue
                    phrase = " ".join(words)
                    if len(phrase) < 4 or len(phrase) > 60:
                        continue
                    seen.add(phrase)
        for phrase in seen:
            counts[phrase] = counts.get(phrase, 0) + 1
    max_df = max(min_df + 1, int(total * max_df_ratio))
    kept = [
        (phrase, count)
        for phrase, count in counts.items()
        if min_df <= count <= max_df
    ]
    kept.sort(
        key=lambda item: (
            -(item[1] * (1.0 + 0.35 * (len(item[0].split()) - 1))),
            -len(item[0]),
            item[0],
        )
    )
    return [phrase for phrase, _ in kept[:max_terms]]

