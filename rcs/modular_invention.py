"""Modular blueprint recombination driven by environmental needs.

Successful assemblies are decomposed into reusable structural modules
(subgraphs).  Later generations transplant and recombine those modules,
while changing environmental needs decide which capabilities matter.
This produces compounding design search without a technology tree: modules
are discovered from working structures, not unlocked in a fixed order.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from collections import Counter
from typing import Dict, List, Sequence, Tuple

from rcs.invention import (
    Assembly,
    Part,
    _clean_relations,
    evaluate,
    mutate,
    random_assembly,
    recombine,
)


@dataclass(frozen=True)
class Need:
    """An environmental task profile: capability weights plus scarcity."""

    name: str
    weights: Dict[str, float]
    scarce: Tuple[str, ...] = ()


NEEDS: Tuple[Need, ...] = (
    Need("cold_and_wet", {"shelter": 3.0, "containment": 1.0,
                          "fluid_transport": 0.5}, ("metal",)),
    Need("river_crossing", {"span": 3.0, "mobility": 1.5,
                            "containment": 0.5}, ("stone",)),
    Need("migration", {"mobility": 3.0, "lifting": 1.0,
                       "containment": 1.0}, ("metal", "glass")),
    Need("drought", {"fluid_transport": 3.0, "containment": 2.0,
                     "shelter": 0.5}, ("wood",)),
    Need("construction", {"lifting": 2.5, "span": 1.5,
                          "cutting": 1.5, "rotary_power": 1.0}, ()),
)


@dataclass
class Module:
    """A reusable subgraph extracted from a successful blueprint.

    Credit is contextual: a module that helps under one environmental need
    may be useless under another, so outcomes are recorded per need.
    Outcomes from other needs still count, but at a discounted weight --
    that discount is the transfer prior, not evidence of local success.
    """

    assembly: Assembly
    utility: float
    origin_need: str
    uses: int = 0
    trials_by_need: Dict[str, int] = field(default_factory=dict)
    successes_by_need: Dict[str, int] = field(default_factory=dict)
    gain_by_need: Dict[str, float] = field(default_factory=dict)

    @property
    def signature(self):
        return self.assembly.signature

    @property
    def trials(self) -> int:
        return sum(self.trials_by_need.values())

    @property
    def successes(self) -> int:
        return sum(self.successes_by_need.values())

    def record_outcome(self, need_name: str, gain: float) -> None:
        """Credit one transplant by its pre-mutation gain over the parent.

        Measuring before the extra mutation step keeps the credit attached
        to the module intervention itself rather than to later noise.
        """
        self.trials_by_need[need_name] = self.trials_by_need.get(need_name, 0) + 1
        if gain > 0.01:
            self.successes_by_need[need_name] = (
                self.successes_by_need.get(need_name, 0) + 1
            )
        self.gain_by_need[need_name] = self.gain_by_need.get(need_name, 0.0) + gain

    def credit(self, need_name: str) -> float:
        """Smoothed contextual value: success rate plus mean gain.

        Success is rare (the parent is already an elite), so the Beta prior
        is centred near a 2% base rate; a handful of trials cannot swing
        the estimate.  Other-need outcomes enter at quarter weight.
        """
        local_trials = self.trials_by_need.get(need_name, 0)
        local_successes = self.successes_by_need.get(need_name, 0)
        local_gain = self.gain_by_need.get(need_name, 0.0)
        other_trials = self.trials - local_trials
        other_successes = self.successes - local_successes
        other_gain = sum(self.gain_by_need.values()) - local_gain
        effective_trials = local_trials + 0.25 * other_trials
        effective_successes = local_successes + 0.25 * other_successes
        effective_gain = local_gain + 0.25 * other_gain
        success_rate = (effective_successes + 1.0) / (effective_trials + 50.0)
        mean_gain = effective_gain / (effective_trials + 20.0)
        return 2.0 * success_rate + mean_gain

    def selection_score(self, need_name: str, total_trials: int) -> float:
        """UCB-style score: proven contextual credit plus exploration.

        Unlike the legacy rule, raw reuse count earns nothing by itself;
        a module must actually have improved its parents to be preferred,
        while untried modules keep an exploration bonus so the library
        does not freeze around early winners.
        """
        local_trials = self.trials_by_need.get(need_name, 0)
        exploration = 0.08 * math.sqrt(
            math.log(total_trials + 2.0) / (local_trials + 1.0)
        )
        return 0.35 * self.utility + self.credit(need_name) + exploration

    def retention_score(self) -> float:
        """Value for library pruning: best contextual credit anywhere.

        A module specialised for a need that is not current must survive
        until that need recurs, so pruning looks across contexts.
        """
        contexts = set(self.trials_by_need) | {self.origin_need}
        return 0.35 * self.utility + max(self.credit(n) for n in contexts)


def need_score(assembly: Assembly, need: Need) -> float:
    caps = evaluate(assembly)
    total_weight = sum(need.weights.values())
    weighted = sum(caps[k] * w for k, w in need.weights.items()) / total_weight
    scarcity = 0.03 * sum(1 for p in assembly.parts if p.material in need.scarce)
    return weighted + 0.20 * caps["best"] - 0.025 * caps["cost"] - scarcity


def extract_modules(assembly: Assembly, need: Need) -> List[Module]:
    """Extract relation-centred subgraphs of two to four parts."""
    neighbours: Dict[int, set] = {i: set() for i in range(len(assembly.parts))}
    for a, _, b in assembly.relations:
        neighbours[a].add(b)
        neighbours[b].add(a)

    modules: List[Module] = []
    seen = set()
    for a, _, b in assembly.relations:
        node_sets = [{a, b}]
        extras = sorted((neighbours[a] | neighbours[b]) - {a, b})
        for extra in extras[:3]:
            node_sets.append({a, b, extra})
        for nodes in node_sets:
            ordered = sorted(nodes)
            remap = {old: new for new, old in enumerate(ordered)}
            parts = tuple(assembly.parts[i] for i in ordered)
            relations = tuple(
                (remap[x], name, remap[y])
                for x, name, y in assembly.relations
                if x in nodes and y in nodes
            )
            sub = Assembly(parts, _clean_relations(parts, relations))
            if sub.signature in seen or not sub.relations:
                continue
            seen.add(sub.signature)
            utility = need_score(sub, need) + 0.35 * evaluate(sub)["best"]
            if utility > 0.18:
                modules.append(Module(sub, utility, need.name))
    return modules


def transplant(base: Assembly, module: Module, rng: random.Random) -> Assembly:
    """Insert a known module into another blueprint and connect the graphs."""
    if len(base.parts) + len(module.assembly.parts) > 9:
        # Replace a suffix rather than growing without bound.
        keep = max(2, 9 - len(module.assembly.parts))
        base = Assembly(base.parts[:keep], tuple(
            r for r in base.relations if r[0] < keep and r[2] < keep
        ))
    offset = len(base.parts)
    parts = base.parts + module.assembly.parts
    relations = list(base.relations)
    relations.extend(
        (a + offset, name, b + offset)
        for a, name, b in module.assembly.relations
    )
    # A connector makes the module part of the larger machine/building.
    for _ in range(12):
        candidate = (
            rng.randrange(offset),
            rng.choice(("binds", "supports", "transfers_motion", "spans")),
            offset + rng.randrange(len(module.assembly.parts)),
        )
        cleaned = _clean_relations(parts, relations + [candidate])
        if candidate in cleaned:
            relations.append(candidate)
            break
    module.uses += 1
    return Assembly(parts, _clean_relations(parts, relations))


def simulate(generations: int = 125, population: int = 220, seed: int = 42,
             modules_enabled: bool = True,
             module_policy: str = "credit") -> Dict[str, object]:
    """Run need-driven invention, optionally with a module library.

    ``module_policy`` is ``"credit"`` (contextual credit assignment with
    exploration) or ``"legacy"`` (prefer modules by utility plus raw
    reuse count), kept as an ablation baseline.
    """
    if module_policy not in ("credit", "legacy"):
        raise ValueError(f"unknown module_policy: {module_policy!r}")
    rng = random.Random(seed)
    pop = [random_assembly(rng) for _ in range(population)]
    library: Dict[object, Module] = {}
    seen = set()
    history: List[Dict[str, object]] = []
    archive: Dict[str, Dict[str, object]] = {}
    series: List[Dict[str, object]] = []
    invention_events: List[Dict[str, object]] = []
    child_outcomes: Dict[str, Dict[str, int]] = {
        origin: {"total": 0, "success": 0}
        for origin in ("module", "recombine", "mutation")
    }
    phase_length = 25  # needs recur, so cultural memory can be tested

    for generation in range(generations):
        need = NEEDS[(generation // phase_length) % len(NEEDS)]
        scored = []
        signature_counts = Counter(a.signature for a in pop)
        for assembly in pop:
            novelty = 0.0 if assembly.signature in seen else 0.05
            seen.add(assembly.signature)
            crowding = 0.03 * (signature_counts[assembly.signature] - 1)
            score = need_score(assembly, need) + novelty - crowding
            scored.append((score, assembly))
            caps = evaluate(assembly)
            for name, value in caps.items():
                if name in {"best", "cost"}:
                    continue
                adjusted = value - 0.005 * (len(assembly.parts) + len(assembly.relations))
                if name not in archive or adjusted > archive[name]["adjusted"]:
                    previous = archive.get(name, {}).get("score")
                    if previous is not None and value - previous >= 0.01:
                        invention_events.append({
                            "generation": generation + 1,
                            "capability": name,
                            "delta": round(value - previous, 4),
                            "need": need.name,
                            "modules": len(library),
                        })
                    archive[name] = {
                        "score": round(value, 3),
                        "adjusted": adjusted,
                        "design": assembly.describe(),
                        "need": need.name,
                    }
        scored.sort(key=lambda item: item[0], reverse=True)
        elites = [assembly for _, assembly in scored[: max(24, population // 4)]]

        new_modules = 0
        if modules_enabled:
            for elite in elites[:15]:
                for module in extract_modules(elite, need):
                    old = library.get(module.signature)
                    if old is None:
                        library[module.signature] = module
                        new_modules += 1
                    elif module.utility > old.utility:
                        module.uses = old.uses
                        module.trials_by_need = dict(old.trials_by_need)
                        module.successes_by_need = dict(old.successes_by_need)
                        module.gain_by_need = dict(old.gain_by_need)
                        library[module.signature] = module
            # Keep the library usable: prefer useful and repeatedly reused modules.
            if len(library) > 160:
                if module_policy == "credit":
                    rank_key = lambda m: m.retention_score()
                else:
                    rank_key = lambda m: m.utility + 0.01 * m.uses
                ranked = sorted(
                    library.values(), key=rank_key, reverse=True
                )[:160]
                library = {m.signature: m for m in ranked}

        if generation % phase_length == phase_length - 1 or generation == generations - 1:
            history.append({
                "generation": generation + 1,
                "need": need.name,
                "best_need_score": round(scored[0][0], 3),
                "modules": len(library),
                "module_reuses": sum(m.uses for m in library.values()),
                "mean_parts": round(
                    sum(len(a.parts) for a in pop) / len(pop), 2
                ),
            })

        series.append({
            "generation": generation + 1,
            "need": need.name,
            "best_need_score": scored[0][0],
            "archive_total": sum(v["score"] for v in archive.values()),
            "modules": len(library),
            "new_modules": new_modules,
            "inventions": len(invention_events),
        })

        children: List[Assembly] = elites[:20]
        module_list = list(library.values())
        elite_scores = {assembly: score for score, assembly in scored}
        while len(children) < population:
            roll = rng.random()
            origin = "mutation"
            baseline = None
            if modules_enabled and module_list and roll < 0.35:
                origin = "module"
                candidates = rng.sample(
                    module_list, min(8, len(module_list))
                )
                if module_policy == "credit":
                    total_trials = sum(m.trials for m in module_list)
                    module = max(
                        candidates,
                        key=lambda m: m.selection_score(need.name, total_trials)
                        + rng.random() * 0.01,
                    )
                else:
                    module = max(
                        candidates,
                        key=lambda m: m.utility + 0.01 * m.uses
                        + rng.random() * 0.05,
                    )
                parent = rng.choice(elites)
                baseline = elite_scores[parent]
                child = transplant(parent, module, rng)
                if module_policy == "credit":
                    gain = need_score(child, need) - need_score(parent, need)
                    module.record_outcome(need.name, gain)
            elif roll < 0.75:
                origin = "recombine"
                parent_a, parent_b = rng.choice(elites), rng.choice(elites)
                baseline = max(elite_scores[parent_a], elite_scores[parent_b])
                child = recombine(parent_a, parent_b, rng)
            else:
                parent = rng.choice(elites)
                baseline = elite_scores[parent]
                child = parent
            if rng.random() < 0.75:
                child = mutate(child, rng)
            child_outcomes[origin]["total"] += 1
            if baseline is not None and need_score(child, need) > baseline + 0.01:
                child_outcomes[origin]["success"] += 1
            children.append(child)
        pop = children

    top_modules = sorted(
        library.values(), key=lambda m: (m.uses, m.utility), reverse=True
    )[:8]
    return {
        "history": history,
        "archive": archive,
        "module_count": len(library),
        "module_reuses": sum(m.uses for m in library.values()),
        "series": series,
        "invention_events": invention_events,
        "child_outcomes": child_outcomes,
        "module_policy": module_policy if modules_enabled else None,
        "module_credit": {
            "trials": sum(m.trials for m in library.values()),
            "successes": sum(m.successes for m in library.values()),
            "modules_tried": sum(1 for m in library.values() if m.trials),
        },
        "top_modules": [
            {
                "uses": m.uses,
                "utility": round(m.utility, 3),
                "origin_need": m.origin_need,
                "trials": m.trials,
                "successes": m.successes,
                "trials_by_need": dict(m.trials_by_need),
                "design": m.assembly.describe(),
            }
            for m in top_modules
        ],
    }


def compare(seed: int = 42, generations: int = 125,
            population: int = 220) -> Dict[str, Dict[str, object]]:
    """Ablation: identical search with and without modular recombination."""
    return {
        "with_modules": simulate(generations, population, seed, True, "credit"),
        "with_modules_legacy": simulate(
            generations, population, seed, True, "legacy"
        ),
        "without_modules": simulate(generations, population, seed, False),
    }


if __name__ == "__main__":
    result = compare()
    for label, run in result.items():
        print(label, "modules", run["module_count"],
              "reuses", run["module_reuses"])
        for row in run["history"]:
            print(" ", row)
        print(" ", {k: v["score"] for k, v in sorted(run["archive"].items())})
