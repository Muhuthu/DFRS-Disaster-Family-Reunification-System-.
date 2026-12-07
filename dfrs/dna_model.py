"""
DFRS DNA identification model (STR profiles).

Why STR profiles
----------------
Disaster victim identification compares Short Tandem Repeat (STR)
profiles: at each of ~15-20 standard locations ("loci") on the genome a
person has two numbers ("alleles"), one inherited from each parent.
Example profile:

    D8S1179:13,14; D21S11:29,30.2; TH01:6,9.3; FGA:22,24; AMEL:X,Y

Two kinds of comparison are made:

* Identity   - the found person's sample vs. a sample of the missing
               person themself (toothbrush, hairbrush, medical sample).
               Every locus must have the same two alleles.
* Kinship    - the found person's sample vs. a biological parent or
               child of the missing person. At every locus the two must
               share at least one allele (Mendelian inheritance).

The strength of evidence is a likelihood ratio (LR) computed from allele
frequencies in a reference population (dna_reference_profiles table):

    identity LR = 1 / random match probability
    kinship  LR = combined parentage index

This is still an academic prototype on synthetic data. It is not a
validated forensic tool.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field


# The 15 autosomal STR loci used by AmpFLSTR Identifiler / classic CODIS
# plus Amelogenin (sex marker, not used for statistics).
LOCI = [
    "D8S1179", "D21S11", "D7S820", "CSF1PO", "D3S1358",
    "TH01", "D13S317", "D16S539", "D2S1338", "D19S433",
    "vWA", "TPOX", "D18S51", "D5S818", "FGA",
]
SEX_LOCUS = "AMEL"
_LOCUS_LOOKUP = {name.upper(): name for name in LOCI + [SEX_LOCUS]}

MIN_LOCI = 8                    # fewer compared loci -> inconclusive
MAX_KINSHIP_INCONSISTENCIES = 1 # one mismatch allowed for mutation
MUTATION_RATE = 0.002           # per locus per generation (typical)

LR_STRONG = 10_000              # >= this: strong support
LR_MODERATE = 100               # >= this: moderate support

_ALLELE_RE = re.compile(r"^(\d{1,2}(\.\d)?|X|Y)$", re.I)


class ProfileFormatError(ValueError):
    pass


@dataclass
class STRProfile:
    loci: dict[str, tuple[str, str]]      # locus -> (allele1, allele2), sorted
    sex: tuple[str, str] | None = None

    def to_string(self) -> str:
        parts = [f"{loc}:{a},{b}" for loc, (a, b) in self.loci.items()]
        if self.sex:
            parts.append(f"{SEX_LOCUS}:{self.sex[0]},{self.sex[1]}")
        return "; ".join(parts)


def _allele_sort_key(allele: str):
    try:
        return (0, float(allele))
    except ValueError:
        return (1, allele)


def parse_profile(text: str) -> STRProfile:
    """
    Parse an STR profile string.

    Accepted: entries separated by ';', '|' or new lines; locus and
    alleles separated by ':' or '='; alleles separated by ',' or '/'.
    A single allele (e.g. "TH01:9") means homozygous (9,9).
    """
    if not text or not text.strip():
        raise ProfileFormatError("The DNA profile is empty.")

    entries = [e.strip() for e in re.split(r"[;\n|]+", text) if e.strip()]
    loci: dict[str, tuple[str, str]] = {}
    sex = None

    for entry in entries:
        if ":" in entry:
            name, _, alleles = entry.partition(":")
        elif "=" in entry:
            name, _, alleles = entry.partition("=")
        else:
            raise ProfileFormatError(
                f"'{entry}' is not in LOCUS:allele,allele format."
            )

        key = name.strip().upper().replace(" ", "")
        if key in ("AMELOGENIN", "AMEL"):
            key = SEX_LOCUS
        locus = _LOCUS_LOOKUP.get(key)
        if not locus:
            raise ProfileFormatError(f"Unknown locus '{name.strip()}'.")

        values = [a.strip().upper() for a in re.split(r"[,/ ]+", alleles) if a.strip()]
        if len(values) == 1:
            values = values * 2
        if len(values) != 2:
            raise ProfileFormatError(f"Locus {locus} must have one or two alleles.")
        for v in values:
            if not _ALLELE_RE.match(v):
                raise ProfileFormatError(f"Invalid allele '{v}' at {locus}.")
        values = tuple(sorted(values, key=_allele_sort_key))

        if locus == SEX_LOCUS:
            sex = values
        else:
            if locus in loci:
                raise ProfileFormatError(f"Locus {locus} appears twice.")
            loci[locus] = values

    if not loci:
        raise ProfileFormatError("No STR loci found in the profile.")

    # Keep the standard order
    ordered = {loc: loci[loc] for loc in LOCI if loc in loci}
    return STRProfile(ordered, sex)


def is_str_profile(text: str) -> bool:
    try:
        parse_profile(text)
        return True
    except ProfileFormatError:
        return False


# ----------------------------------------------------------------------
# Allele frequencies
# ----------------------------------------------------------------------

@dataclass
class AlleleFrequencies:
    freqs: dict[str, dict[str, float]]
    sample_size: int

    def get(self, locus: str, allele: str) -> float:
        # Minimum allele frequency 5/2N (NRC II recommendation) so rare
        # or unseen alleles do not produce absurdly large LRs.
        floor = 5.0 / (2 * max(self.sample_size, 1))
        return max(self.freqs.get(locus, {}).get(allele, 0.0), floor)


def build_frequencies(profile_strings: list[str]) -> AlleleFrequencies:
    counts: dict[str, Counter] = {loc: Counter() for loc in LOCI}
    n = 0
    for text in profile_strings:
        try:
            profile = parse_profile(text)
        except ProfileFormatError:
            continue
        n += 1
        for loc, (a, b) in profile.loci.items():
            counts[loc][a] += 1
            counts[loc][b] += 1

    freqs = {}
    for loc, counter in counts.items():
        total = sum(counter.values())
        if total:
            freqs[loc] = {allele: c / total for allele, c in counter.items()}
    return AlleleFrequencies(freqs, n)


# ----------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------

@dataclass
class LocusResult:
    locus: str
    alleles_a: tuple[str, str]
    alleles_b: tuple[str, str]
    identical: bool
    shares_allele: bool
    genotype_freq: float          # for identity statistic
    parentage_index: float        # for kinship statistic


@dataclass
class DNAComparison:
    loci_compared: int
    identity_matches: int
    kinship_consistent: int
    identity_score: float          # % loci identical
    kinship_score: float           # % loci sharing an allele
    random_match_probability: float | None
    identity_lr: float | None
    kinship_lr: float | None
    hypothesis: str                # identity / parent_child / excluded / inconclusive
    conclusion: str
    strength: str                  # strong / moderate / limited / none
    match_score: float             # the score saved to dna_match_records
    sex_a: tuple[str, str] | None = None
    sex_b: tuple[str, str] | None = None
    loci: list[LocusResult] = field(default_factory=list)

    @property
    def identity_lr_text(self) -> str:
        return format_lr(self.identity_lr)

    @property
    def kinship_lr_text(self) -> str:
        return format_lr(self.kinship_lr)

    @property
    def rmp_text(self) -> str:
        if not self.random_match_probability:
            return "-"
        return f"1 in {format_big(1 / self.random_match_probability)}"


def format_big(x: float) -> str:
    if x is None:
        return "-"
    if x >= 1e6:
        exp = int(math.floor(math.log10(x)))
        return f"{x / 10 ** exp:.2f} × 10^{exp}"
    return f"{x:,.0f}"


def format_lr(lr: float | None) -> str:
    if lr is None:
        return "-"
    if lr < 1:
        return f"{lr:.3g}"
    return format_big(lr)


def _genotype_frequency(alleles, locus, freqs: AlleleFrequencies) -> float:
    a, b = alleles
    pa = freqs.get(locus, a)
    if a == b:
        return pa * pa
    pb = freqs.get(locus, b)
    return 2 * pa * pb


def _parentage_index(g1, g2, locus, freqs: AlleleFrequencies) -> float:
    """
    LR for 'g1 is parent of g2' vs 'unrelated' at one locus, the other
    parent untyped. P(child | parent) / P(child | random).
    The parent-child LR is symmetric, so the direction does not matter.
    """
    x, y = g2
    px, py = freqs.get(locus, x), freqs.get(locus, y)

    if x == y:
        p_given_parent = sum(0.5 * (t == x) * px for t in g1)
        p_random = px * px
    else:
        p_given_parent = sum(0.5 * ((t == x) * py + (t == y) * px) for t in g1)
        p_random = 2 * px * py

    if p_given_parent == 0:
        # Inconsistent locus: allow for a mutation instead of returning
        # zero, so one mismatch does not wipe out all other evidence.
        return MUTATION_RATE / (2 * min(px, py))
    return p_given_parent / p_random


def compare_profiles(text_a: str, text_b: str, freqs: AlleleFrequencies) -> DNAComparison:
    """
    Compare two STR profiles under both hypotheses (same person and
    parent/child) and report which one the evidence supports.
    Raises ProfileFormatError if either profile is not a valid STR profile.
    """
    a = parse_profile(text_a)
    b = parse_profile(text_b)

    common = [loc for loc in LOCI if loc in a.loci and loc in b.loci]
    results: list[LocusResult] = []
    rmp = 1.0
    kinship_lr = 1.0

    for loc in common:
        ga, gb = a.loci[loc], b.loci[loc]
        identical = ga == gb
        shares = bool(set(ga) & set(gb))
        gf = _genotype_frequency(gb, loc, freqs)
        pi = _parentage_index(ga, gb, loc, freqs)
        results.append(LocusResult(loc, ga, gb, identical, shares, gf, pi))
        if identical:
            rmp *= gf
        kinship_lr *= pi

    n = len(common)
    identical_count = sum(r.identical for r in results)
    shared_count = sum(r.shares_allele for r in results)
    mismatches = n - identical_count
    inconsistencies = n - shared_count

    identity_score = round(100 * identical_count / n, 2) if n else 0.0
    kinship_score = round(100 * shared_count / n, 2) if n else 0.0

    identity_lr = (1 / rmp) if (n and mismatches == 0) else None
    kin_lr = kinship_lr if n and inconsistencies <= MAX_KINSHIP_INCONSISTENCIES else None

    sex_note = ""
    if a.sex and b.sex and a.sex != b.sex:
        sex_note = " Note: the Amelogenin (sex) markers differ."

    if n < MIN_LOCI:
        hypothesis, strength = "inconclusive", "none"
        conclusion = (
            f"Only {n} loci could be compared (minimum {MIN_LOCI}). "
            "A fuller profile is needed."
        )
        score = identity_score
    elif identity_lr is not None:
        hypothesis = "identity"
        strength = _strength(identity_lr)
        conclusion = (
            f"All {n} compared loci are identical. The profiles are "
            f"{format_lr(identity_lr)} times more likely if both samples "
            "come from the same person than from two unrelated people."
        )
        score = identity_score
    elif mismatches == 1:
        hypothesis, strength = "inconclusive", "limited"
        conclusion = (
            f"{identical_count} of {n} loci are identical and one differs. "
            "This is most likely the same person with a typing or allele "
            "drop-out error at one locus, or a very close relative. "
            "Re-test the samples before deciding."
        )
        score = identity_score
    elif kin_lr is not None and kin_lr >= LR_MODERATE:
        hypothesis = "parent_child"
        strength = _strength(kin_lr)
        conclusion = (
            f"The samples are not from the same person, but {shared_count} of "
            f"{n} loci are consistent with a parent-child relationship. "
            f"Combined parentage index: {format_lr(kin_lr)}."
        )
        score = kinship_score
    elif mismatches >= 2 and (inconsistencies > MAX_KINSHIP_INCONSISTENCIES):
        hypothesis, strength = "excluded", "none"
        conclusion = (
            f"{mismatches} of {n} loci differ and {inconsistencies} loci share "
            "no allele. The samples are excluded as the same person and as "
            "parent/child."
        )
        score = identity_score
    else:
        hypothesis, strength = "inconclusive", "limited"
        conclusion = (
            "The result does not clearly support either relationship. "
            "Re-test the samples or obtain another family reference."
        )
        score = max(identity_score, kinship_score)

    return DNAComparison(
        loci_compared=n,
        identity_matches=identical_count,
        kinship_consistent=shared_count,
        identity_score=identity_score,
        kinship_score=kinship_score,
        random_match_probability=rmp if identity_lr is not None else None,
        identity_lr=identity_lr,
        kinship_lr=kin_lr,
        hypothesis=hypothesis,
        conclusion=conclusion + ("" if hypothesis == "parent_child" else sex_note),
        strength=strength,
        match_score=score,
        sex_a=a.sex,
        sex_b=b.sex,
        loci=results,
    )


def _strength(lr: float) -> str:
    if lr >= LR_STRONG:
        return "strong"
    if lr >= LR_MODERATE:
        return "moderate"
    return "limited"


def compare_legacy_profiles(profile1: str, profile2: str) -> float | None:
    """
    Old marker-overlap method, kept only so DNA records saved before the
    STR format still open. Score = shared markers / max markers.
    """
    m1 = [m.strip() for m in (profile1 or "").split("-") if m.strip()]
    m2 = [m.strip() for m in (profile2 or "").split("-") if m.strip()]
    if not m1 or not m2:
        return None
    return float(sum(1 for m in m1 if m in m2) / max(len(m1), len(m2)) * 100)
