"""RCS Engine facade (Phase 1).

Phase 1 scope: register observations, identify states, store and update
relations, retrieve data, and explore relation paths backward from a
goal. A found path is *structural evidence only* — it does not prove a
causal relationship. That distinction is carried in ``BackwardResult``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .agency import (
    Curiosity,
    LanguageGrounding,
    LongTermMemory,
    MetaLearner,
    OtherAgentModel,
    Planner,
    SelfModel,
)
from .analogy import AnalogyEngine
from .backward import (
    BackwardPath,
    BackwardReasoningEngine,
    BackwardSearchResult,
)
from .bidirectional import BidirectionalEngine
from .causal import CausalDiscoveryEngine
from .concept import ConceptDiscoveryEngine
from .consolidation import MemoryConsolidator
from .counterfactual import CounterfactualEngine
from .intervention import InterventionPlanner
from .refinement import ConceptRefiner
from .language import LanguageInterface
from .probabilistic import ProbabilisticEngine
from .provenance import ProvenanceLog
from .reconstruction import RuleReconstructor
from .representation import RepresentationEngine
from .research_loop import ResearchLoop
from .self_learning import SelfLearningEngine
from .structure import ErrorDrivenRediscovery, StructureHierarchy
from .relation import (
    Direction,
    Observation,
    Relation,
    RelationEngine,
    RelationPattern,
)
from .state import State, StateEngine
from .transition import (
    PredictionResult,
    StateTransition,
    TransitionEngine,
)


@dataclass(frozen=True)
class BackwardResult:
    """Result of backward path exploration from a goal state.

    ``paths`` are observed relation paths ending at ``target``.
    ``causal_claim`` is always ``False`` in Phase 1: path existence and
    causal proof are different things.
    """

    target: str
    paths: tuple[tuple[str, ...], ...]
    evidence: tuple[Observation, ...]
    causal_claim: bool = False
    note: str = (
        "Paths show observed relational structure only; "
        "they do not prove causation."
    )


class RCSEngine:
    """Relational Causal Space Engine — Phase 1 minimal core."""

    def __init__(self) -> None:
        self.states = StateEngine()
        self.relations = RelationEngine()
        self.transitions = TransitionEngine()
        self.backward = BackwardReasoningEngine(self.transitions)
        self.provenance = ProvenanceLog()
        self.probabilistic = ProbabilisticEngine(self.transitions)
        self.bidirectional = BidirectionalEngine(
            self.transitions, self.backward
        )
        self.causal = CausalDiscoveryEngine(self.transitions, self.relations)
        self.concepts = ConceptDiscoveryEngine(
            self.relations, self.transitions
        )
        self.representation = RepresentationEngine(
            self.relations, self.transitions
        )
        self.self_learning = SelfLearningEngine(self.transitions)
        self.counterfactual = CounterfactualEngine(self.probabilistic)
        self.language = LanguageInterface()
        self.planner = Planner(self.transitions)
        self.curiosity = Curiosity()
        self.grounding = LanguageGrounding()
        self.self_model = SelfModel()
        self.long_term_memory = LongTermMemory()
        self.other_agents = OtherAgentModel()
        self.meta_learner = MetaLearner()
        self.analogy = AnalogyEngine()
        self.intervention = InterventionPlanner()
        self.refiner = ConceptRefiner()
        self.consolidator = MemoryConsolidator()
        self.reconstructor = RuleReconstructor()
        self.hierarchy = StructureHierarchy()
        self.rediscovery = ErrorDrivenRediscovery(
            self.concepts, self.self_learning, self.hierarchy
        )
        self.research_loop = ResearchLoop(
            self.transitions,
            self.concepts,
            self.self_learning,
            self.provenance,
        )

    # -- observation -----------------------------------------------------
    def observe(
        self,
        source: str,
        target: str,
        relation_type: str = "related_to",
        *,
        confidence: float = 1.0,
        metadata: Mapping[str, Any] | None = None,
        observed_from: str | None = None,
    ) -> Observation:
        """Observe a relation between two states, registering both."""
        self.states.register(source)
        self.states.register(target)
        relation = Relation(
            source=source,
            target=target,
            relation_type=relation_type,
            confidence=confidence,
            metadata=dict(metadata or {}),
            observed_from=observed_from,
        )
        return self.relations.add(relation)

    def add_relation(
        self,
        source: str,
        target: str,
        relation_type: str = "related_to",
        *,
        confidence: float = 1.0,
        metadata: Mapping[str, Any] | None = None,
        observed_from: str | None = None,
        inferred: bool = False,
    ) -> Relation:
        """Register a relation, registering both states with State Engine.

        ``inferred=True`` marks a relation obtained by inference rather
        than direct observation.
        """
        self.states.register(source)
        self.states.register(target)
        return self.relations.add_relation(
            source,
            target,
            relation_type,
            confidence=confidence,
            metadata=metadata,
            observed_from=observed_from,
            inferred=inferred,
        )

    def add_state(
        self, state_id: str, features: Mapping[str, Any] | None = None
    ) -> State:
        """Register a state (optionally with observed features)."""
        return self.states.register(state_id, features)

    def update_relation(
        self,
        source: str,
        target: str,
        relation_type: str = "related_to",
        *,
        confidence: float | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Relation:
        """Change an existing relation after the fact."""
        return self.relations.update(
            source,
            target,
            relation_type,
            confidence=confidence,
            metadata=metadata,
        )

    # -- retrieval -------------------------------------------------------
    def get_state(self, state_id: str) -> State | None:
        return self.states.get(state_id)

    def predecessors(self, state_id: str) -> tuple[str, ...]:
        """Observed immediate predecessors of a state."""
        return tuple(r.source for r in self.relations.incoming(state_id))

    def successors(self, state_id: str) -> tuple[str, ...]:
        """Observed immediate successors of a state."""
        return tuple(r.target for r in self.relations.outgoing(state_id))

    def get_relations(
        self, state_id: str | None = None, *, direction: Direction = "both"
    ) -> tuple[Relation, ...]:
        """All relations, or those touching ``state_id``."""
        return self.relations.get_relations(state_id, direction=direction)

    def get_neighbors(
        self, state_id: str, *, direction: Direction = "both"
    ) -> tuple[str, ...]:
        """State ids adjacent to ``state_id``."""
        return self.relations.get_neighbors(state_id, direction=direction)

    def find_path(
        self, start: str, goal: str, *, max_depth: int | None = None
    ) -> tuple[str, ...] | None:
        """Shortest observed chain from ``start`` to ``goal``, if any.

        A chain existing does not mean ``start`` directly causes
        ``goal``.
        """
        return self.relations.find_path(start, goal, max_depth=max_depth)

    def find_all_paths(
        self, start: str, goal: str, *, max_depth: int | None = None
    ) -> tuple[tuple[str, ...], ...]:
        """All simple observed chains from ``start`` to ``goal``."""
        return self.relations.find_all_paths(
            start, goal, max_depth=max_depth
        )

    def detect_common_patterns(
        self, *, path_length: int = 3, min_support: int = 2
    ) -> tuple[RelationPattern, ...]:
        """Chain structures shared by disjoint examples, without
        attaching human-language meaning to them."""
        return self.relations.detect_common_patterns(
            path_length=path_length, min_support=min_support
        )

    # -- transitions (Phase 3, independent of relations) -----------------
    def add_transition(
        self,
        before: str,
        after: str,
        condition: str | None = None,
        *,
        observed_from: str | None = None,
        confidence: float = 1.0,
        inferred: bool = False,
    ) -> StateTransition:
        """Record a state change, registering both states.

        A transition is not a relation: recording one does not create
        the other.
        """
        self.states.register(before)
        self.states.register(after)
        return self.transitions.add_transition(
            before,
            after,
            condition,
            observed_from=observed_from,
            confidence=confidence,
            inferred=inferred,
        )

    def get_transitions(
        self, state_id: str | None = None, *, direction: Direction = "both"
    ) -> tuple[StateTransition, ...]:
        """All transitions, or those touching ``state_id``."""
        return self.transitions.get_transitions(state_id, direction=direction)

    def get_successors(
        self, state_id: str, *, condition: str | None = None
    ) -> tuple[str, ...]:
        """States observed after ``state_id`` via transitions."""
        return self.transitions.get_successors(state_id, condition=condition)

    def get_predecessors(
        self, state_id: str, *, condition: str | None = None
    ) -> tuple[str, ...]:
        """States observed before ``state_id`` via transitions."""
        return self.transitions.get_predecessors(state_id, condition=condition)

    def predict_next(
        self, state_id: str, condition: str | None = None
    ) -> PredictionResult:
        """Predict next-state candidates from observed transitions.

        The result is a model prediction, not an observed fact; with
        no observations it reports itself unpredictable.
        """
        return self.transitions.predict_next(state_id, condition)

    def find_transition_path(
        self, start: str, goal: str, *, max_depth: int | None = None
    ) -> tuple[str, ...] | None:
        """Shortest chain of observed transitions from start to goal."""
        return self.transitions.find_transition_path(
            start, goal, max_depth=max_depth
        )

    # -- backward reasoning over transitions (Phase 4) -------------------
    def get_possible_predecessors(
        self,
        target: str,
        *,
        condition: str | None = None,
        min_confidence: float = 0.0,
        observed_only: bool = True,
    ) -> tuple[str, ...]:
        """Direct predecessor candidates from observed transitions."""
        return self.backward.get_possible_predecessors(
            target,
            condition=condition,
            min_confidence=min_confidence,
            observed_only=observed_only,
        )

    def find_backward_paths(
        self,
        target: str,
        *,
        max_depth: int = 5,
        max_candidates: int | None = None,
        condition: str | None = None,
        min_confidence: float = 0.0,
        observed_only: bool = True,
    ) -> tuple[BackwardPath, ...]:
        """Candidate transition paths ending at ``target``."""
        return self.backward.find_backward_paths(
            target,
            max_depth=max_depth,
            max_candidates=max_candidates,
            condition=condition,
            min_confidence=min_confidence,
            observed_only=observed_only,
        )

    def find_backward_chains(
        self, target: str, **kwargs: object
    ) -> tuple[tuple[str, ...], ...]:
        """State chains ending at ``target`` (see find_backward_paths)."""
        return self.backward.find_backward_chains(target, **kwargs)

    def explain_backward_result(
        self, result: BackwardSearchResult
    ) -> str:
        """Explain a backward search result in plain text."""
        return self.backward.explain_backward_result(result)

    # -- backward exploration --------------------------------------------
    def solve_backward(
        self,
        target: str,
        *,
        max_depth: int | None = None,
        source: str = "relations",
        max_candidates: int | None = None,
        condition: str | None = None,
        min_confidence: float = 0.0,
        observed_only: bool = True,
    ) -> BackwardResult | BackwardSearchResult:
        """Explore paths that end at ``target``.

        ``source="relations"`` (default, Phase 1 behaviour) walks
        relations in reverse. ``source="transitions"`` (Phase 4) runs
        goal-directed search over observed transitions and returns a
        candidate set with scores that are not reverse probabilities.
        """
        if source == "transitions":
            return self.backward.solve_backward(
                target,
                max_depth=5 if max_depth is None else max_depth,
                max_candidates=max_candidates,
                condition=condition,
                min_confidence=min_confidence,
                observed_only=observed_only,
            )
        if source != "relations":
            raise ValueError(f"Unknown source: {source!r}")
        if target not in self.states:
            return BackwardResult(target=target, paths=(), evidence=())

        paths: list[tuple[str, ...]] = []

        def walk(current: str, suffix: tuple[str, ...]) -> None:
            if max_depth is not None and len(suffix) > max_depth:
                return
            preds = [p for p in self.predecessors(current) if p not in suffix]
            if not preds:
                if len(suffix) > 1:
                    paths.append(suffix)
                return
            for pred in preds:
                walk(pred, (pred, *suffix))

        walk(target, (target,))

        used = {
            (path[i], path[i + 1])
            for path in paths
            for i in range(len(path) - 1)
        }
        evidence = tuple(
            obs
            for obs in self.relations.observations()
            if (obs.relation.source, obs.relation.target) in used
        )
        return BackwardResult(
            target=target, paths=tuple(paths), evidence=evidence
        )
