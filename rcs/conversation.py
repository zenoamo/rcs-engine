"""Final conversational assembly: dialogue + memory + intention.

A small talker that learns facts from sentences, answers questions
from them, resolves pronouns, and says unknown when it does not know.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .dialogue import DialogueEngine
from .agency import LongTermMemory


@dataclass
class ConversationalAgent:
    dialogue: DialogueEngine = field(default_factory=DialogueEngine)
    memory: LongTermMemory = field(default_factory=LongTermMemory)

    def teach(self, tokens: list[str],
              meaning: tuple[str, str, str]) -> str:
        self.dialogue.learn_sentence(tokens, meaning)
        self.memory.store(set(tokens), " ".join(tokens))
        return "覚えた"

    def talk(self, tokens: list[str]) -> str:
        intention = self.dialogue.intention(tokens)
        if intention == "question":
            answer = self.dialogue.answer(
                [t for t in tokens if t not in ("?", "who", "what")]
            )
            return answer if answer != "unknown" else "分からない"
        meaning = self.dialogue.parse(tokens)
        if meaning:
            self.dialogue.facts.add(meaning)
            self.memory.store(set(tokens), " ".join(tokens))
            return f"{meaning[0]}が{meaning[2]}を{meaning[1]}、だね"
        recalled = self.memory.recall(set(tokens), limit=1)
        if recalled:
            return f"前に「{recalled[0]}」って話したね"
        return "分からない"
