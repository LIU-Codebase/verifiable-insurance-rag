from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class Segment:
    id: str
    doc_id: str
    parent: str | None
    role: str
    text: str
    pages: tuple[int, ...]
    source_block_ids: tuple[str, ...]
    number: str | None = None


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    logical_segment_id: str
    doc_id: str
    heading_path: str
    text: str
    pages: tuple[int, ...]
    source_block_ids: tuple[str, ...]


@dataclass(eq=False)
class Document:
    doc_id: str
    insurer: str
    product: str
    edition: str
    segments: dict[str, Segment]
    chunks: dict[str, Chunk]


@dataclass(frozen=True)
class Query:
    question: str
    sections: tuple[str, ...]
    topics: tuple[str, ...]
    question_type: str
    numeric_constraints: tuple[str, ...]
    terms: tuple[str, ...]
    investigations: tuple[str, ...] = ()


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    reason: str = "Lexical match"
    article: str | None = None
    related: tuple[tuple[str, str], ...] = ()
    reference_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Qualification:
    kind: str
    source_field: str
    cue: str


@dataclass(frozen=True)
class EvidenceLink:
    evidence_id: str
    relation: str


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    doc_id: str
    chunk_id: str
    logical_segment_id: str
    heading_path: str
    pages: tuple[int, ...]
    source_block_ids: tuple[str, ...]
    quote: str
    start: int
    end: int
    edition: str = ""
    article: str | None = None
    section_heading: str = ""
    classifications: tuple[str, ...] = ()
    classification_status: str = "provisional"
    qualifications: tuple[Qualification, ...] = ()
    retrieval_reason: str = ""
    related_evidence: tuple[EvidenceLink, ...] = ()
    reference_notes: tuple[str, ...] = ()
    provenance: str = "not_checked"
    semantic_support: str = "not_checked"


@dataclass(frozen=True)
class ClauseFact:
    attribute: str
    value: str
    evidence_ids: tuple[str, ...]


FactType = Literal[
    "coverage_basis",
    "insured_event",
    "exclusion",
    "exception",
    "optional_guarantee",
    "schedule_parameter",
    "coverage_limit",
    "guarantee_activation",
    "notification_deadline",
    "deadline_extension",
    "business_interruption_trigger",
    "coverage_dependency",
    "indemnity_basis",
    "waiting_period",
    "indemnity_period",
    "coverage_duration",
    "payment_qualification",
    "indemnity_formula",
    "premium_suspension",
    "premium_extension",
    "premium_due_dates",
    "instalment_option",
    "instalment_loading",
]


@dataclass(frozen=True)
class PremiumTerms:
    suspension_days: int | None = None
    suspension_hour: int | None = None
    start_event: str | None = None
    resumption_wording: str | None = None
    scope_wording: str | None = None
    replaced_days: int | None = None
    extended_days: int | None = None
    frequency: str | None = None
    loading_percent: str | None = None


@dataclass(frozen=True)
class InterruptionTerms:
    referenced_section: str | None = None
    purchase_requirement: str | None = None
    measurement_basis: str | None = None
    formula: str | None = None
    parameters: tuple[str, ...] = ()
    formula_expressions: tuple[str, ...] = ()
    period_quantity: int | None = None
    period_unit: str | None = None
    limits: tuple[str, ...] = ()
    qualifications: tuple[str, ...] = ()


@dataclass(frozen=True)
class DeadlineTerms:
    quantity: int | None
    unit: str
    day_type: str
    triggers: tuple[str, ...]
    recipients: tuple[str, ...]
    conditions: str
    targets: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ContractFact:
    fact_id: str
    doc_id: str
    edition: str
    insurance_section: str
    article: str | None
    pages: tuple[int, ...]
    concept: str
    fact_type: FactType
    normalized_value: str | None
    wording: str
    governing_evidence_id: str
    supporting_evidence_ids: tuple[str, ...]
    wording_field: Literal["quote", "heading_path"] = "quote"
    related_exclusions: tuple[str, ...] = ()
    related_exceptions: tuple[str, ...] = ()
    applicable_conditions: tuple[str, ...] = ()
    activation_conditions: tuple[str, ...] = ()
    schedule_parameters: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    applicability: Literal[
        "product_wording", "contractual_condition", "schedule_required"
    ] = "product_wording"
    customer_applicability: Literal["unknown", "not_assessed"] = "not_assessed"
    interpretation: Literal["direct_wording", "rule_inference"] = "direct_wording"
    extraction_method: str = "contract_rules_v1"
    review_status: Literal["established", "needs_review"] = "established"
    semantic_verification: Literal["not_checked"] = "not_checked"
    numeric_context: tuple[str, ...] = ()
    subclause: str | None = None
    interruption: InterruptionTerms | None = None
    deadline: DeadlineTerms | None = None
    premium: PremiumTerms | None = None


@dataclass(frozen=True)
class PotentialConflict:
    concept: str
    doc_id: str
    edition: str
    insurance_section: str
    fact_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    status: str = "potential_numeric_conflict"


@dataclass(frozen=True)
class Candidate:
    rank: int
    score: float
    evidence_id: str


@dataclass
class ComparisonItem:
    doc_id: str
    insurer: str
    product: str
    edition: str
    status: Literal["needs_review", "insufficient_evidence"]
    coverage: Literal["not_established"]
    candidates: list[Candidate]
    facts: list[ClauseFact]
    review_notes: tuple[str, ...] = ()
    contract_fact_ids: tuple[str, ...] = ()
    product_fact_status: Literal["product_facts_available", "needs_review"] = (
        "needs_review"
    )


@dataclass(frozen=True)
class AuditFinding:
    evidence_id: str
    provenance: Literal["provenance_verified"]
    semantic_support: Literal["not_checked"]


@dataclass(frozen=True)
class ProvisionRelationship:
    doc_id: str
    edition: str
    section: str
    source_fact_id: str
    source_article: str | None
    source_subclause: str | None
    target_article: str | None
    target_subclause: str | None
    relation: str
    resolution: str
    condition_wording: str
    activation_evidence_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    target_span: tuple[int, int] | None = None
    target_section: str | None = None


@dataclass(frozen=True)
class ComparisonSide:
    doc_id: str
    product: str
    edition: str
    sections: tuple[str, ...]
    fact_ids: tuple[str, ...]
    values: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    exclusion_evidence: tuple[str, ...]
    exception_evidence: tuple[str, ...]
    activation_evidence: tuple[str, ...]
    schedule_parameters: tuple[str, ...]
    numeric_contexts: tuple[tuple[str, ...], ...]
    qualification_fact_ids: tuple[str, ...] = ()
    condition_evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProductComparison:
    comparison_id: str
    concept: str
    section: str
    guarantee: str
    products: tuple[ComparisonSide, ComparisonSide]
    outcome: Literal[
        "same",
        "different",
        "conditional_difference",
        "insufficient_evidence",
        "not_comparable",
    ]
    explanation: str
    unresolved: tuple[str, ...]
    semantic_verification: str = "not_checked"


@dataclass
class ComparisonResult:
    revision: str
    query: Query
    status: Literal["needs_review", "product_facts_available"]
    side_by_side: list[ComparisonItem]
    evidence: list[Evidence]
    audit: list[AuditFinding]
    limitations: list[str]
    timings: dict[str, float]
    contract_facts: list[ContractFact] = field(default_factory=list)
    potential_conflicts: list[PotentialConflict] = field(default_factory=list)
    comparisons: list[ProductComparison] = field(default_factory=list)
    relationships: list[ProvisionRelationship] = field(default_factory=list)
