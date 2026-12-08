"""AG News experiment: external data -> RCS observations -> evaluation.

Leakage rules enforced here:
- test rows are never passed to training;
- prediction functions receive text only, never the label;
- exact-text overlap between train/validation/test is checked and
  overlapping validation/test rows are dropped and counted;
- the split method, seed, dataset id/revision and licence note are
  recorded in the saved results.

Requires the optional ``datasets`` library (Hugging Face Datasets).
The core RCS engine itself stays dependency-free.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rcs.calibration import (
    expected_calibration_error,
    fit_temperature,
    softmax,
)
from rcs.engine import RCSEngine

DATASET_ID = "SetFit/ag_news"
LICENCE_NOTE = (
    "AG News via Hugging Face (SetFit/ag_news); dataset card lists no "
    "explicit licence in the datasets-server metadata checked "
    "2026-12-08, so use is limited to local research/evaluation and "
    "the data itself is not redistributed in this repository."
)
_TOKEN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    train_limit: int = 2000
    validation_limit: int = 500
    test_limit: int = 500
    dataset_id: str = DATASET_ID
    model_version: str = "rcs-ag-news-1"


@dataclass(frozen=True)
class Observation:
    """RCS observation adapted from one external row."""

    source_id: str
    raw_text: str
    tokens: tuple[str, ...]
    label: int | None  # None at prediction time
    history: tuple[str, ...] = ("raw", "lowercase", "tokenize")


def adapt(source_id: str, text: str, label: int | None) -> Observation:
    return Observation(
        source_id=source_id,
        raw_text=text,
        tokens=tuple(_TOKEN.findall(text.lower())),
        label=label,
    )


def load_rows(config: ExperimentConfig) -> tuple[list, list, list, dict]:
    """Load AG News with Hugging Face Datasets and split it.

    Train/validation come from a seeded shuffle of the official train
    split; test comes from the official test split. Returns
    (train, validation, test, metadata).
    """
    from datasets import load_dataset  # optional dependency

    revision = None
    try:
        from huggingface_hub import HfApi

        revision = HfApi().dataset_info(config.dataset_id).sha
    except Exception:
        revision = None

    train_ds = load_dataset(config.dataset_id, split="train")
    test_ds = load_dataset(config.dataset_id, split="test")
    shuffled = train_ds.shuffle(seed=config.seed)
    need = config.train_limit + config.validation_limit
    head = shuffled.select(range(min(need, len(shuffled))))
    train = [
        adapt(f"train:{i}", row["text"], int(row["label"]))
        for i, row in enumerate(head.select(range(config.train_limit)))
    ]
    validation = [
        adapt(f"validation:{i}", row["text"], int(row["label"]))
        for i, row in enumerate(
            head.select(
                range(config.train_limit, min(need, len(head)))
            )
        )
    ]
    test = [
        adapt(f"test:{i}", row["text"], int(row["label"]))
        for i, row in enumerate(
            test_ds.select(range(min(config.test_limit, len(test_ds))))
        )
    ]
    metadata = {
        "dataset_id": config.dataset_id,
        "dataset_revision": revision,
        "split_method": (
            "official train split shuffled with seed, first "
            f"{config.train_limit} train, next "
            f"{config.validation_limit} validation; official test "
            f"split first {config.test_limit}"
        ),
        "licence": LICENCE_NOTE,
    }
    return train, validation, test, metadata


def deduplicate(
    train: list[Observation],
    validation: list[Observation],
    test: list[Observation],
) -> tuple[list[Observation], list[Observation], dict]:
    """Drop validation/test rows whose exact text appears in train."""
    train_texts = {o.raw_text for o in train}
    val_kept = [o for o in validation if o.raw_text not in train_texts]
    test_kept = [o for o in test if o.raw_text not in train_texts]
    report = {
        "validation_dropped_overlap": len(validation) - len(val_kept),
        "test_dropped_overlap": len(test) - len(test_kept),
    }
    return val_kept, test_kept, report


@dataclass
class RCSClassifier:
    """Token-label relations + token transitions inside RCSEngine."""

    engine: RCSEngine = field(default_factory=RCSEngine)
    label_counts: Counter = field(default_factory=Counter)
    token_label: dict = field(
        default_factory=lambda: defaultdict(Counter)
    )
    bigram_label: dict = field(
        default_factory=lambda: defaultdict(Counter)
    )
    label_token_total: Counter = field(default_factory=Counter)
    vocabulary: set = field(default_factory=set)

    def train(self, observations: list[Observation]) -> None:
        for obs in observations:
            assert obs.label is not None
            label_state = f"label:{obs.label}"
            self.label_counts[obs.label] += 1
            for token in obs.tokens:
                self.vocabulary.add(token)
                self.token_label[token][obs.label] += 1
                self.label_token_total[obs.label] += 1
                self.engine.add_relation(token, label_state, "indicates")
            for before, after in zip(obs.tokens, obs.tokens[1:]):
                self.bigram_label[(before, after)][obs.label] += 1
                self.engine.add_transition(
                    before, after, condition=label_state
                )

    # -- prediction: text only, labels are never passed in ----------
    def _scores(
        self, tokens: tuple[str, ...], use_concepts: bool
    ) -> dict[int, float]:
        labels = sorted(self.label_counts)
        total_docs = sum(self.label_counts.values())
        vocab = max(len(self.vocabulary), 1)
        scores = {}
        for label in labels:
            score = math.log(self.label_counts[label] / total_docs)
            denom = self.label_token_total[label] + vocab
            for token in tokens:
                count = self.token_label.get(token, Counter())[label]
                score += math.log((count + 1) / denom)
            if use_concepts:
                # Structural bonus: adjacent-token transitions that
                # were observed under this label (concept-level
                # structure rather than single-token frequency).
                for pair in zip(tokens, tokens[1:]):
                    seen = self.bigram_label.get(pair, Counter())[label]
                    if seen:
                        score += 0.5 * math.log1p(seen)
            scores[label] = score
        return scores

    def predict(
        self, text: str, use_concepts: bool = True
    ) -> tuple[int, float, float]:
        """Return (label, confidence, unseen_token_rate)."""
        obs = adapt("predict", text, None)
        if not obs.tokens or not any(
            t in self.vocabulary for t in obs.tokens
        ):
            majority = self.label_counts.most_common(1)[0][0]
            return majority, 0.0, 1.0
        scores = self._scores(obs.tokens, use_concepts)
        best = max(scores, key=scores.get)
        peak = max(scores.values())
        weights = {
            k: math.exp(v - peak) for k, v in scores.items()
        }
        confidence = weights[best] / sum(weights.values())
        unseen = sum(
            t not in self.vocabulary for t in obs.tokens
        ) / len(obs.tokens)
        return best, confidence, unseen

    def scores_for(self, text: str) -> dict[int, float]:
        obs = adapt("predict", text, None)
        return self._scores(obs.tokens, use_concepts=True)

    def predict_frequency(self, text: str) -> int:
        obs = adapt("predict", text, None)
        scores: Counter = Counter()
        for token in obs.tokens:
            for label, count in self.token_label.get(
                token, Counter()
            ).items():
                scores[label] += count
        if not scores:
            return self.label_counts.most_common(1)[0][0]
        return scores.most_common(1)[0][0]

    def save(self, path: Path) -> None:
        data = {
            "label_counts": dict(self.label_counts),
            "vocabulary_size": len(self.vocabulary),
            "token_label": {
                t: dict(c) for t, c in self.token_label.items()
            },
        }
        path.write_text(json.dumps(data), encoding="utf-8")


def _accuracy(predict_fn, rows: list[Observation]) -> float:
    if not rows:
        return 0.0
    correct = sum(predict_fn(o.raw_text) == o.label for o in rows)
    return correct / len(rows)


def run_experiment(
    config: ExperimentConfig | None = None,
    rows: tuple[list, list, list, dict] | None = None,
    output_dir: Path | None = None,
) -> dict:
    config = config or ExperimentConfig()
    started = time.time()
    train, validation, test, metadata = rows or load_rows(config)
    validation, test, dedup = deduplicate(train, validation, test)

    # Learning curve: validation accuracy vs training fraction.
    curve = {}
    for fraction in (0.25, 0.5, 1.0):
        subset = train[: max(1, int(len(train) * fraction))]
        probe = RCSClassifier()
        probe.train(subset)
        curve[str(fraction)] = _accuracy(
            lambda text, p=probe: p.predict(text)[0], validation
        )

    # Concept stability: signatures from half the data vs all of it.
    half = RCSClassifier()
    half.train(train[: len(train) // 2])
    half_signatures = {
        c.signature for c in half.engine.concepts.discover()
    }

    model = RCSClassifier()
    model.train(train)
    concepts = model.engine.concepts.discover()
    signatures = {c.signature for c in concepts}
    union = half_signatures | signatures
    stability = (
        len(half_signatures & signatures) / len(union) if union else 1.0
    )

    majority = model.label_counts.most_common(1)[0][0]
    predictions = []
    confidences, unseen_rates = [], []
    for obs in test:
        label, confidence, unseen = model.predict(obs.raw_text)
        predictions.append(
            {
                "source_id": obs.source_id,
                "predicted": label,
                "confidence": confidence,
                "unseen_token_rate": unseen,
                # revealed only after prediction, for scoring
                "actual": obs.label,
            }
        )
        confidences.append(confidence)
        unseen_rates.append(unseen)

    # Calibration: fit temperature on validation only, apply to test.
    temperature = fit_temperature(
        [(model.scores_for(o.raw_text), o.label) for o in validation]
    )
    raw_conf, cal_conf, correct_flags = [], [], []
    for obs in test:
        scores = model.scores_for(obs.raw_text)
        raw = softmax(scores, 1.0)
        cal = softmax(scores, temperature)
        best = max(scores, key=scores.get)
        raw_conf.append(raw[best])
        cal_conf.append(cal[best])
        correct_flags.append(best == obs.label)
    calibration = {
        "temperature_fit_on": "validation",
        "temperature": temperature,
        "test_ece_before": expected_calibration_error(
            raw_conf, correct_flags
        ),
        "test_ece_after": expected_calibration_error(
            cal_conf, correct_flags
        ),
        "mean_confidence_before": sum(raw_conf) / len(raw_conf),
        "mean_confidence_after": sum(cal_conf) / len(cal_conf),
    }

    results = {
        "config": asdict(config),
        **metadata,
        "sizes": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "leakage_check": dedup,
        "training_accuracy": _accuracy(
            lambda t: model.predict(t)[0], train
        ),
        "validation_accuracy": _accuracy(
            lambda t: model.predict(t)[0], validation
        ),
        "test_accuracy": _accuracy(
            lambda t: model.predict(t)[0], test
        ),
        "baselines_test_accuracy": {
            "majority_class": _accuracy(lambda t: majority, test),
            "frequency": _accuracy(model.predict_frequency, test),
            "rcs_without_concepts": _accuracy(
                lambda t: model.predict(t, use_concepts=False)[0], test
            ),
            "full_rcs": _accuracy(lambda t: model.predict(t)[0], test),
        },
        "concept_discovery_count": len(concepts),
        "concept_signatures": sorted(signatures),
        "concept_stability_half_vs_full": stability,
        "mean_prediction_confidence": (
            sum(confidences) / len(confidences) if confidences else 0.0
        ),
        "mean_unseen_token_rate": (
            sum(unseen_rates) / len(unseen_rates) if unseen_rates else 0.0
        ),
        "learning_curve_validation": curve,
        "calibration": calibration,
        "processing_seconds": time.time() - started,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save(output_dir / "model.json")
        (output_dir / "predictions.json").write_text(
            json.dumps(predictions, indent=2), encoding="utf-8"
        )
        (output_dir / "results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
    return results


def main() -> None:
    output = Path(__file__).parent / "results" / "ag_news"
    results = run_experiment(output_dir=output)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
