"""Open-ended invention without a technology tree or recipe list.

Agents assemble material parts with physical relations.  The simulator does
not contain named artifacts, unlock prerequisites, or crafting recipes: it
only evaluates continuous physical consequences of a structure (support,
enclosure, rotation, leverage, containment, cutting, and so on).  Buildings,
machines, and tools are therefore descriptions assigned *after* a useful
structure is discovered, not targets supplied in advance.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple


# Material properties are physical affordances, not technology levels.
MATERIALS: Dict[str, Dict[str, float]] = {
    "wood":  {"strength": 0.55, "flexibility": 0.45, "density": 0.45,
              "insulation": 0.65, "water_resistance": 0.35, "edge": 0.15},
    "stone": {"strength": 0.95, "flexibility": 0.05, "density": 0.95,
              "insulation": 0.35, "water_resistance": 0.80, "edge": 0.55},
    "clay":  {"strength": 0.35, "flexibility": 0.20, "density": 0.65,
              "insulation": 0.70, "water_resistance": 0.25, "edge": 0.05},
    "fiber": {"strength": 0.30, "flexibility": 0.95, "density": 0.20,
              "insulation": 0.55, "water_resistance": 0.20, "edge": 0.00},
    "bone":  {"strength": 0.70, "flexibility": 0.25, "density": 0.60,
              "insulation": 0.30, "water_resistance": 0.55, "edge": 0.65},
    "metal": {"strength": 0.90, "flexibility": 0.35, "density": 0.90,
              "insulation": 0.10, "water_resistance": 0.90, "edge": 0.95},
    "glass": {"strength": 0.25, "flexibility": 0.05, "density": 0.55,
              "insulation": 0.45, "water_resistance": 0.95, "edge": 0.80},
}

# Geometric forms obtainable by shaping matter.  Again, these are primitives,
# not finished inventions.
FORMS: Dict[str, Dict[str, float]] = {
    "rod":   {"length": 1.0, "area": 0.15, "volume": 0.10, "roundness": 0.25,
              "flatness": 0.10, "hollowness": 0.00, "edge": 0.10},
    "beam":  {"length": 1.0, "area": 0.35, "volume": 0.35, "roundness": 0.05,
              "flatness": 0.45, "hollowness": 0.00, "edge": 0.05},
    "plate": {"length": 0.65, "area": 1.00, "volume": 0.20, "roundness": 0.05,
              "flatness": 1.00, "hollowness": 0.00, "edge": 0.15},
    "block": {"length": 0.35, "area": 0.45, "volume": 1.00, "roundness": 0.00,
              "flatness": 0.55, "hollowness": 0.00, "edge": 0.00},
    "disc":  {"length": 0.45, "area": 0.75, "volume": 0.25, "roundness": 1.00,
              "flatness": 0.65, "hollowness": 0.00, "edge": 0.10},
    "shell": {"length": 0.55, "area": 0.80, "volume": 0.75, "roundness": 0.45,
              "flatness": 0.20, "hollowness": 1.00, "edge": 0.05},
    "tube":  {"length": 0.90, "area": 0.30, "volume": 0.55, "roundness": 0.70,
              "flatness": 0.05, "hollowness": 0.85, "edge": 0.05},
    "wedge": {"length": 0.45, "area": 0.35, "volume": 0.30, "roundness": 0.00,
              "flatness": 0.35, "hollowness": 0.00, "edge": 1.00},
    "cord":  {"length": 1.00, "area": 0.05, "volume": 0.05, "roundness": 0.35,
              "flatness": 0.00, "hollowness": 0.00, "edge": 0.00},
    "sheet": {"length": 0.75, "area": 1.00, "volume": 0.05, "roundness": 0.10,
              "flatness": 0.90, "hollowness": 0.00, "edge": 0.05},
}

RELATIONS = (
    "supports", "spans", "encloses", "covers", "contains",
    "rotates_on", "lever_over", "binds", "transfers_motion",
)


@dataclass(frozen=True)
class Part:
    material: str
    form: str


@dataclass(frozen=True)
class Assembly:
    parts: Tuple[Part, ...]
    relations: Tuple[Tuple[int, str, int], ...]

    @property
    def signature(self) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        """A structural signature used for novelty, independent of naming."""
        return (
            tuple(sorted(f"{p.material}:{p.form}" for p in self.parts)),
            tuple(sorted(r[1] for r in self.relations)),
        )

    def describe(self) -> str:
        parts = ", ".join(f"{p.material} {p.form}" for p in self.parts)
        rels = ", ".join(r[1] for r in self.relations)
        return f"[{parts}] via [{rels}]"


def _sat(x: float) -> float:
    """Saturating response: more structure helps, with diminishing returns."""
    return x / (1.0 + x) if x > 0 else 0.0


def evaluate(assembly: Assembly) -> Dict[str, float]:
    """Evaluate physical capabilities; no artifact names or recipes are used."""
    parts = assembly.parts
    rel = {name: 0 for name in RELATIONS}
    for _, name, _ in assembly.relations:
        rel[name] += 1

    def material_mean(key: str) -> float:
        return sum(MATERIALS[p.material][key] for p in parts) / len(parts)

    def form_sum(key: str) -> float:
        return sum(FORMS[p.form][key] for p in parts)

    strength = material_mean("strength")
    insulation = material_mean("insulation")
    water = material_mean("water_resistance")
    mass = sum(MATERIALS[p.material]["density"] * FORMS[p.form]["volume"]
               for p in parts)
    edge = max(MATERIALS[p.material]["edge"] * FORMS[p.form]["edge"]
               for p in parts)
    discs = sum(1 for p in parts if p.form == "disc")
    platforms = sum(1 for p in parts if p.form in {"plate", "beam", "block"})
    handles = sum(1 for p in parts if p.form in {"rod", "beam", "cord"})

    capabilities = {
        # A building-like outcome: enclosed, covered, insulated, supported.
        "shelter": _sat(rel["encloses"] + rel["covers"]) *
                   _sat(form_sum("area")) * (0.35 + 0.65 * insulation) *
                   _sat(rel["supports"] + strength),
        # A bridge/platform-like outcome.
        "span": _sat(rel["spans"]) * _sat(form_sum("length")) *
                strength * _sat(rel["supports"] + 0.5),
        # A vehicle-like outcome: round parts rotating under a platform.
        "mobility": _sat(discs) * _sat(rel["rotates_on"]) *
                    _sat(platforms) * max(0.15, 1.0 - mass / 8.0),
        # A crane/lever-like outcome.
        "lifting": _sat(rel["lever_over"]) * _sat(form_sum("length")) *
                   strength * _sat(rel["binds"] + rel["supports"]),
        # A container-like outcome.
        "containment": _sat(form_sum("hollowness")) *
                       _sat(rel["contains"] + rel["covers"] * 0.5) *
                       (0.3 + 0.7 * water),
        # A cutting-tool-like outcome.
        "cutting": edge * _sat(handles) * _sat(rel["binds"] + 0.5),
        # A rotary-machine-like outcome: rotation coupled to motion transfer.
        "rotary_power": _sat(discs) * _sat(rel["rotates_on"]) *
                        _sat(rel["transfers_motion"]) * strength,
        # A fluid-moving outcome from hollow, connected passages.
        "fluid_transport": _sat(form_sum("hollowness")) *
                           _sat(rel["contains"] + rel["transfers_motion"]) *
                           water,
    }
    capabilities["cost"] = mass + 0.15 * len(parts) + 0.03 * len(assembly.relations)
    capabilities["best"] = max(
        v for k, v in capabilities.items() if k != "cost"
    )
    return capabilities




def _part_plausible(part: Part) -> bool:
    """Material/form compatibility from properties, not an unlock rule."""
    m = MATERIALS[part.material]
    if part.form == "cord":
        return m["flexibility"] >= 0.30
    if part.form == "wedge":
        return m["edge"] >= 0.15
    if part.form == "sheet":
        return m["flexibility"] >= 0.20 or part.material in {"metal", "glass"}
    if part.form == "shell":
        return part.material != "fiber"
    return True


def _random_part(rng: random.Random) -> Part:
    while True:
        part = Part(rng.choice(tuple(MATERIALS)), rng.choice(tuple(FORMS)))
        if _part_plausible(part):
            return part


def _relation_plausible(parts: Sequence[Part], a: int, name: str, b: int) -> bool:
    """A relation must be geometrically possible for the two parts."""
    fa, fb = parts[a].form, parts[b].form
    forms = {fa, fb}
    if name == "rotates_on":
        return "disc" in forms and bool(forms & {"rod", "beam", "block", "tube"})
    if name in {"encloses", "covers"}:
        return bool(forms & {"plate", "sheet", "shell"})
    if name == "contains":
        return bool(forms & {"shell", "tube"})
    if name == "lever_over":
        return bool(forms & {"rod", "beam", "cord"})
    if name == "spans":
        return bool(forms & {"beam", "rod", "plate"})
    if name == "transfers_motion":
        return bool(forms & {"disc", "cord", "rod", "tube"})
    if name == "binds":
        return "cord" in forms or parts[a].material == "fiber" or parts[b].material == "fiber"
    if name == "supports":
        return bool(forms & {"block", "beam", "plate", "rod"})
    return True

def _clean_relations(parts: Sequence[Part],
                     relations: Iterable[Tuple[int, str, int]]) -> Tuple[Tuple[int, str, int], ...]:
    """Keep assemblies physically legible: valid, unique, bounded relations."""
    unique = []
    seen = set()
    for a, name, b in relations:
        if a == b or not (0 <= a < len(parts)) or not (0 <= b < len(parts)) or not _relation_plausible(parts, a, name, b):
            continue
        item = (a, name, b)
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return tuple(unique[: max(4, 2 * len(parts))])

def random_assembly(rng: random.Random, max_parts: int = 7) -> Assembly:
    n = rng.randint(2, max_parts)
    parts = tuple(_random_part(rng) for _ in range(n))
    relations = tuple(
        (rng.randrange(n), rng.choice(RELATIONS), rng.randrange(n))
        for _ in range(rng.randint(n, 3 * n))
    )
    return Assembly(parts, _clean_relations(parts, relations))


def mutate(assembly: Assembly, rng: random.Random) -> Assembly:
    """Small structural change: substitute, add, remove, or rewire."""
    parts = list(assembly.parts)
    relations = list(assembly.relations)
    action = rng.random()
    if action < 0.35 and parts:
        i = rng.randrange(len(parts))
        parts[i] = _random_part(rng)
    elif action < 0.55 and len(parts) < 9:
        parts.append(_random_part(rng))
    elif action < 0.70 and len(parts) > 2:
        i = rng.randrange(len(parts))
        parts.pop(i)
        relations = [
            (a - (a > i), name, b - (b > i))
            for a, name, b in relations if a != i and b != i
        ]
    elif relations and rng.random() < 0.5:
        i = rng.randrange(len(relations))
        a, _, b = relations[i]
        relations[i] = (a, rng.choice(RELATIONS), b)
    elif len(parts) >= 2:
        relations.append((rng.randrange(len(parts)), rng.choice(RELATIONS),
                          rng.randrange(len(parts))))
    if not relations and len(parts) >= 2:
        relations = [(0, rng.choice(RELATIONS), 1)]
    return Assembly(tuple(parts), _clean_relations(parts, relations))


def recombine(a: Assembly, b: Assembly, rng: random.Random) -> Assembly:
    """Cultural recombination: merge substructures from two known designs."""
    cut_a = rng.randint(1, len(a.parts))
    cut_b = rng.randint(0, len(b.parts) - 1)
    parts = a.parts[:cut_a] + b.parts[cut_b:]
    relations: List[Tuple[int, str, int]] = [
        r for r in a.relations if r[0] < cut_a and r[2] < cut_a
    ]
    offset = cut_a - cut_b
    relations.extend(
        (x + offset, name, y + offset)
        for x, name, y in b.relations if x >= cut_b and y >= cut_b
    )
    if len(parts) >= 2:
        relations.append((rng.randrange(len(parts)), rng.choice(RELATIONS),
                          rng.randrange(len(parts))))
    parts = parts[:9]
    return Assembly(parts, _clean_relations(parts, relations))


def invent(generations: int = 120, population: int = 240,
           seed: int = 42) -> Dict[str, Dict[str, object]]:
    """Search structure space and retain the best design per capability.

    Selection combines usefulness, novelty of structural signature, and cost.
    There is no prerequisite order: a complex machine may be found before a
    simple tool if the physical assembly happens to work.
    """
    rng = random.Random(seed)
    pop = [random_assembly(rng) for _ in range(population)]
    seen = set()
    archive: Dict[str, Dict[str, object]] = {}

    for _ in range(generations):
        scored = []
        for assembly in pop:
            caps = evaluate(assembly)
            novelty = 0.0 if assembly.signature in seen else 0.08
            seen.add(assembly.signature)
            ranked = sorted((v for k, v in caps.items() if k not in {"best", "cost"}), reverse=True)
            fitness = ranked[0] + 0.35 * ranked[1] + 0.15 * ranked[2] + novelty - 0.03 * caps["cost"]
            scored.append((fitness, assembly, caps))
            for name, value in caps.items():
                if name in {"best", "cost"}:
                    continue
                adjusted = value - 0.006 * (len(assembly.parts) + len(assembly.relations))
                if name not in archive or adjusted > archive[name]["adjusted"]:
                    archive[name] = {
                        "score": round(value, 3),
                        "adjusted": adjusted,
                        "design": assembly.describe(),
                        "parts": len(assembly.parts),
                        "relations": len(assembly.relations),
                    }
        scored.sort(key=lambda item: item[0], reverse=True)
        parents = [item[1] for item in scored[: max(20, population // 4)]]
        children: List[Assembly] = parents[:20]
        while len(children) < population:
            if rng.random() < 0.45:
                child = recombine(rng.choice(parents), rng.choice(parents), rng)
            else:
                child = rng.choice(parents)
            children.append(mutate(child, rng))
        pop = children
    return archive


if __name__ == "__main__":
    for capability, result in sorted(invent().items()):
        print(capability, result["score"], result["design"])
