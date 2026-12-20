"""General English -> Italian property & casualty insurance vocabulary.

Used only to find candidate articles for English questions in Italian policy
wordings.  Entries describe common insurance concepts; they are not answers and
carry no contractual values.  Italian terms are matched case-insensitively as
word prefixes (``"sovraccaric"`` matches ``"sovraccarico"``).

Each entry: (concept, English pattern, Italian terms, kind).  ``kind`` is
``"peril"`` for events/assets that policies grant or exclude, ``"duty"`` for
obligations and procedures, ``"term"`` for contract mechanics, ``"qualifier"`` for
words that pick the relevant sentence inside an article but never choose the article.
"""

import re

GLOSSARY: list[tuple[str, str, tuple[str, ...], str]] = [
    # Perils and insured events
    ("fire", r"\bfires?\b|\bburn", ("incendio",), "peril"),
    ("lightning", r"\blightning\b", ("fulmine",), "peril"),
    (
        "explosion",
        r"\bexplo(?:sion|de)|\bburst(?:ing)? (?:of )?(?:boiler|tank)",
        ("esplosione", "scoppio", "implosione"),
        "peril",
    ),
    ("smoke", r"\bsmoke\b", ("fumo",), "peril"),
    (
        "water damage",
        r"\bwater damage|\bburst(?:s|ing)? (?:water )?pipe|\bleak(?:s|age|ing)?\b|\bpipes?\b.*\bburst|\bsoak",
        (
            "acqua condotta",
            "bagnamento",
            "allagamento",
            "fuoriuscita di acqua",
            "rottura di impianti",
            "danni da acqua",
            "spese di ricerca",
        ),
        "peril",
    ),
    (
        "flooding",
        r"\bflood(?:s|ing)?\b|\binundation\b|\boverflow",
        ("alluvione", "inondazione", "esondazione"),
        "peril",
    ),
    ("earthquake", r"\bearthquakes?\b|\bseismic\b", ("terremoto", "sisma"), "peril"),
    (
        "landslide",
        r"\blandslides?\b|\bsubsidence\b",
        ("frana", "franamento", "cedimento", "smottamento"),
        "peril",
    ),
    (
        "storm",
        r"\bstorms?\b|\bwind(?:storm)?s?\b|\bhurricanes?\b|\btornado",
        ("eventi atmosferici", "uragano", "bufera", "tempesta", "vento", "trombe d"),
        "peril",
    ),
    ("hail", r"\bhail", ("grandine",), "peril"),
    (
        "snow load",
        r"\bsnow\b",
        ("sovraccarico neve", "sovraccarico di neve", "neve"),
        "peril",
    ),
    ("frost", r"\bfrost\b|\bfreez", ("gelo",), "peril"),
    (
        "glass",
        r"\bglass\b|\bwindows?\b|\bpanes?\b|\blastre\b",
        ("lastre", "cristalli", "vetri"),
        "peril",
    ),
    (
        "electrical phenomenon",
        r"\belectrical (?:surge|phenomen|damage|fault)|\bpower surge|\bsurges?\b|\bshort[- ]circuit",
        (
            "fenomeno elettrico",
            "fenomeni elettrici",
            "sovratensioni",
            "correnti, scariche",
        ),
        "peril",
    ),
    (
        "electronic equipment",
        r"\belectronic (?:equipment|devices?)|\bcomputers?\b|\bhardware\b",
        ("apparecchiature elettroniche", "elettronica"),
        "peril",
    ),
    (
        "machinery breakdown",
        r"\bmachinery breakdown|\bbreakdown\b|\bmechanical failure",
        ("guasti macchine", "guasto macchine", "rottura macchinari"),
        "peril",
    ),
    (
        "refrigerated goods",
        r"\brefrigerat|\bcold storage|\bfreezers?\b",
        ("merci in refrigerazione", "refrigerazione", "mancato freddo"),
        "peril",
    ),
    ("collapse", r"\bcollapse", ("crollo", "collasso"), "peril"),
    (
        "vandalism",
        r"\bvandal",
        ("atti vandalici", "vandalismo", "atti dolosi"),
        "peril",
    ),
    (
        "riots and strikes",
        r"\briots?\b|\bstrikes?\b|\bcivil commotion|\bsocio[- ]political|\bunrest\b",
        (
            "eventi socio-politici",
            "eventi sociopolitici",
            "tumulti",
            "scioperi",
            "sommosse",
        ),
        "peril",
    ),
    ("terrorism", r"\bterroris", ("terrorismo", "sabotaggio"), "peril"),
    (
        "theft",
        r"\btheft\b|\bsteal|\bstole|\bburglar|\bbreak[- ]in|\bthie(?:f|ves)\b|\brobber",
        ("furto", "rapina", "scasso"),
        "peril",
    ),
    (
        "cash and valuables",
        r"\bcash\b|\bmoney\b|\bvaluables?\b|\bjewel",
        ("valori", "denaro", "preziosi", "trasporto valori"),
        "peril",
    ),
    (
        "outdoor property",
        r"\boutdoors?\b|\bopen air\b|\boutside the building",
        ("all'aperto", "allo scoperto"),
        "peril",
    ),
    (
        "goods in transit",
        r"\btransit\b|\btransport(?:ed|ation)?\b|\bvehicles?\b.*\bgoods|\bgoods\b.*\bvehicles?",
        ("trasporto merci", "merci trasportate", "merci e attrezzature trasportate"),
        "peril",
    ),
    (
        "cyber and data",
        r"\bcyber\b|\bdata\b|\bdigital files?\b|\bsoftware\b|\bhack",
        ("cyber", "dati", "software", "recupero dei dati", "informatic"),
        "peril",
    ),
    (
        "pollution",
        r"\bpollution\b|\bcontaminat",
        ("inquinamento", "contaminazione"),
        "peril",
    ),
    (
        "business interruption",
        r"\bbusiness interruption|\binterruption\b|\bloss of (?:profit|income)|\bdowntime\b",
        (
            "interruzione di attività",
            "interruzione di esercizio",
            "danni indiretti",
            "diaria",
            "margine di contribuzione",
        ),
        "peril",
    ),
    (
        "extra expenses",
        r"\bextra (?:costs?|expenses?)|\badditional costs?",
        ("maggiori costi", "spese straordinarie"),
        "peril",
    ),
    (
        "loss of rent",
        r"\bloss of rent|\brental income",
        ("perdita dei canoni", "pigioni"),
        "peril",
    ),
    # Liability
    (
        "third-party liability",
        r"\bthird[- ]party liability|\bpublic liability|\bvisitor|\bcustomer\b.*\binjur|\bRCT\b|\bgeneral liability",
        ("responsabilità civile verso terzi", "r.c.t", "rct", "danni a terzi"),
        "peril",
    ),
    (
        "employer's liability",
        r"\bemployer'?s liability|\bemployees?\b.*\binjur|\binjur\w*\b.*\bemployees?|\bworkers?\b|\bRCO\b|\bstaff\b.*\baccident",
        ("prestatori di lavoro", "r.c.o", "rco", "infortuni sul lavoro", "inail"),
        "peril",
    ),
    (
        "product liability",
        r"\bproduct liability|\bproducts?\b.*\bdefect|\bRCP\b",
        ("responsabilità civile prodotti", "r.c.p", "rcp", "danni da prodotti"),
        "peril",
    ),
    (
        "legal protection",
        r"\blegal (?:protection|expenses?|costs?|defen[cs]e)|\blawyers?\b|\bdisputes?\b",
        ("tutela legale", "spese legali", "vertenze", "controversie"),
        "peril",
    ),
    (
        "assistance",
        r"\bassistance\b|\bemergency (?:services?|plumber|electrician)",
        ("assistenza", "centrale operativa"),
        "peril",
    ),
    # Claims and duties
    (
        "claim notification",
        r"\bnotif(?:y|ication|ied)\b|\breport(?:ing)? (?:a |the )?(?:claim|loss)|\bhow many days\b|\bdeadline",
        ("denuncia di sinistro", "denuncia del sinistro", "obblighi", "avviso"),
        "duty",
    ),
    (
        "police report",
        r"\bpolice\b|\bauthorit(?:y|ies)\b",
        ("autorità", "denuncia all'autorità", "autorità giudiziaria"),
        "duty",
    ),
    (
        "loss mitigation",
        r"\bmitigat|\bminimi[sz]e the (?:loss|damage)|\bsalvage",
        ("evitare o diminuire il danno", "salvataggio"),
        "duty",
    ),
    (
        "settlement consent",
        r"\bsettle\b|\bsettlement\b|\badmit liability|\badmission",
        (
            "transazione",
            "riconoscimento della propria responsabilità",
            "gestione delle vertenze",
        ),
        "duty",
    ),
    (
        "loss adjustment",
        r"\badjust(?:er|ment)\b|\bappraisal\b|\bexperts?\b",
        ("periti", "perizia", "valutazione del danno"),
        "duty",
    ),
    (
        "indemnity payment",
        r"\bpayment of (?:the )?(?:claim|indemnity)|\bpaid within|\bwhen (?:will|does) .* pay",
        ("pagamento dell'indennizzo", "pagamento dell'indennizzo"),
        "duty",
    ),
    (
        "other insurance",
        r"\bother insurance|\bother polic(?:y|ies)|\bsame risk\b|\bdouble insurance|\bseveral insurers",
        (
            "altre assicurazioni",
            "assicurazione presso diversi assicuratori",
            "diversi assicuratori",
        ),
        "duty",
    ),
    (
        "risk aggravation",
        r"\bincreas\w* (?:the )?risk|\baggravat|\bchange[sd]? (?:of|in|its) (?:the )?(?:activity|risk)|\brisk changes",
        (
            "aggravamento del rischio",
            "aggravamento",
            "variazione del rischio",
            "diminuzione del rischio",
        ),
        "duty",
    ),
    (
        "misrepresentation",
        r"\bmisrepresent|\binaccurate (?:statements?|declarations?)|\bnon[- ]disclosure|\bfalse statements?",
        ("dichiarazioni inesatte", "reticenze"),
        "duty",
    ),
    # Contract mechanics
    (
        "premium payment",
        r"\bpremiums?\b|\binstal{1,2}ments?\b",
        ("premio", "pagamento del premio", "rate di premio", "frazionamento"),
        "term",
    ),
    (
        "indexation",
        r"\bindex(?:ation|ed|ing)?\b|\binflation\b|\bincrease automatically|\bautomatic(?:ally)? (?:increase|adjust)",
        ("indicizzazione", "adeguamento automatico", "indice istat", "indice foi"),
        "term",
    ),
    (
        "renewal and termination",
        r"\brenew(?:al|s|ed)?\b|\bterminat|\bnotice of non-renewal|\bexpir",
        ("durata", "proroga", "disdetta", "rinnovo", "tacito rinnovo"),
        "term",
    ),
    (
        "cancellation after a claim",
        r"\bcancel|\bwithdraw|\brescind",
        ("recesso", "recedere"),
        "term",
    ),
    (
        "territory",
        r"\bterritor|\bcountr(?:y|ies)\b|\babroad\b|\bworldwide\b|\bUSA\b|\bCanada\b",
        (
            "validità territoriale",
            "delimitazione territoriale",
            "estensione territoriale",
        ),
        "term",
    ),
    (
        "deductible",
        r"\bdeductibles?\b|\bexcess(?:es)?\b|\bfranchise\b",
        ("franchigia", "franchigie", "scoperto", "scoperti"),
        "term",
    ),
    (
        "limit",
        r"\blimits?\b|\bmaximum\b|\bcap(?:ped)?\b|\bsum insured",
        (
            "limite di indennizzo",
            "limiti di indennizzo",
            "massimale",
            "somma assicurata",
        ),
        "term",
    ),
    (
        "underinsurance",
        r"\bunderinsur|\bproportional(?:ity)? rule|\baverage clause",
        ("assicurazione parziale", "regola proporzionale", "deroga alla proporzionale"),
        "term",
    ),
    (
        "valuation",
        r"\bnew value\b|\breplacement (?:cost|value)|\bvaluation\b|\bactual value",
        ("valore a nuovo", "stato d'uso", "determinazione del danno"),
        "term",
    ),
    ("subrogation", r"\bsubrogat|\brecourse\b", ("surroga", "rivalsa"), "term"),
    (
        "waiting period",
        r"\bwaiting period|\btime deductible|\bstarts? from the\b",
        ("franchigia temporale", "decorre dal"),
        "term",
    ),
]

COMPILED = [
    (name, re.compile(pattern, re.IGNORECASE), terms, kind)
    for name, pattern, terms, kind in GLOSSARY
]


def concepts(question: str) -> list[tuple[str, tuple[str, ...], str]]:
    """Concepts named in an English (or Italian) question, in glossary order."""
    found = []
    q = question or ""
    for name, pattern, terms, kind in COMPILED:
        if pattern.search(q) or any(
            re.search(r"(?<!\w)" + re.escape(t), q, re.IGNORECASE) for t in terms
        ):
            found.append((name, terms, kind))
    return found
