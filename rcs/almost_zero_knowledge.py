"""Almost-zero-knowledge structural learning for RCS.

The AegisProof-mini prototype proves that a numeric model was trained
from zero weights on committed data.  This module is the RCS analogue:
the thing learned is *structure* (which relation pattern dominates the
observations), and the public output is reduced to almost nothing.

"Almost" is deliberate and the leakage budget is explicit.  The public
transcript contains only:

- a salted commitment to the dataset,
- a salted commitment to the discovered concept,
- one bit: whether held-out support for the concept met a threshold.

Exact counts, exact accuracy, the concept's name, and the observations
themselves never appear in the public output.  Counts are additively
secret-shared among parties, so no single party's share reveals a
count.  This is a protocol *simulation* in one process: the step that
combines shares stands in for an MPC/ZKP backend (as in
AegisProof-mini) and must be replaced by one before any real secrecy
claim.  What this module guarantees today is the shape of the leakage:
commitments plus one threshold bit, nothing else.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

PRIME = (1 << 61) - 1  # Mersenne prime; shares live in this field.

Triple = Tuple[str, str, str]  # (subject, relation, object)

LEAKAGE_BUDGET = (
    "dataset commitment (salted hash)",
    "concept commitment (salted hash)",
    "one bit: held-out support >= threshold",
)


def share(value: int, n_parties: int, rng=None) -> List[int]:
    """Additively secret-share ``value`` among ``n_parties``.

    Any proper subset of shares is uniformly random and reveals
    nothing about the value.
    """
    if n_parties < 2:
        raise ValueError("need at least 2 parties for secret sharing")
    randbelow = rng.randrange if rng is not None else secrets.randbelow
    shares = [randbelow(PRIME) for _ in range(n_parties - 1)]
    shares.append((value - sum(shares)) % PRIME)
    return shares


def reconstruct(shares: Sequence[int]) -> int:
    return sum(shares) % PRIME


def commit(payload: str, salt: bytes) -> str:
    return hashlib.sha256(salt + payload.encode("utf-8")).hexdigest()


def verify_commitment(payload: str, salt: bytes, commitment: str) -> bool:
    return secrets.compare_digest(commit(payload, salt), commitment)


@dataclass(frozen=True)
class PublicTranscript:
    """Everything an outside observer learns.  Nothing else."""

    dataset_commitment: str
    concept_commitment: str
    threshold_met: bool
    leakage: Tuple[str, ...] = LEAKAGE_BUDGET


@dataclass
class _Party:
    """One party's view: shares only, never plaintext counts."""

    count_shares: Dict[str, int]
    support_shares: int = 0


def learn_almost_zero_knowledge(
    train: Iterable[Triple],
    test: Iterable[Triple],
    candidates: Sequence[str],
    threshold: float = 0.5,
    n_parties: int = 3,
    rng=None,
) -> Tuple[PublicTranscript, str, bytes, bytes]:
    """Discover the dominant relation pattern, revealing almost nothing.

    Returns ``(transcript, concept, dataset_salt, concept_salt)``.
    The concept and salts are the private opening; only the transcript
    is public.  Initial state is empty (import-free): no candidate is
    favoured before observations are counted.
    """
    train = list(train)
    test = list(test)
    if not train or not test:
        raise ValueError("need non-empty train and test observations")
    if not candidates:
        raise ValueError("need at least one candidate relation")

    counts = {c: 0 for c in candidates}
    for _, relation, _ in train:
        if relation in counts:
            counts[relation] += 1

    # Secret-share every count; each party sees only random shares.
    parties = [_Party(count_shares={}) for _ in range(n_parties)]
    for candidate, count in counts.items():
        for party, s in zip(parties, share(count, n_parties, rng)):
            party.count_shares[candidate] = s

    # --- MPC/ZKP backend stand-in -------------------------------------
    # A real deployment combines shares inside MPC or proves this step
    # in zero knowledge (AegisProof-mini).  Here we simulate that step;
    # its only outputs are the concept (kept private) and one bit.
    recovered = {
        c: reconstruct([p.count_shares[c] for p in parties]) for c in candidates
    }
    concept = max(candidates, key=lambda c: recovered[c])
    support = sum(1 for _, relation, _ in test if relation == concept)
    for party, s in zip(parties, share(support, n_parties, rng)):
        party.support_shares = s
    recovered_support = reconstruct([p.support_shares for p in parties])
    threshold_met = recovered_support >= threshold * len(test)
    # ------------------------------------------------------------------

    dataset_salt = secrets.token_bytes(32)
    concept_salt = secrets.token_bytes(32)
    dataset_payload = "\n".join(sorted("|".join(t) for t in train + test))
    transcript = PublicTranscript(
        dataset_commitment=commit(dataset_payload, dataset_salt),
        concept_commitment=commit(concept, concept_salt),
        threshold_met=threshold_met,
    )
    return transcript, concept, dataset_salt, concept_salt
