"""Society layer: language, norms, division of labor, records."""
import random
from collections import Counter
class Society:
    def __init__(self, agents=100, seed=4):
        self.rng=random.Random(seed); self.agents=agents
        self.roles=[self.rng.choice(["farmer","smith","sailor","scribe"]) for _ in range(agents)]
        self.words={}; self.records=[]
    def invent_word(self, concept):
        w="".join(self.rng.choice("aeioumnkstr") for _ in range(4))
        self.words[concept]=w; return w
    def run(self, generations=100):
        for gen in range(generations):
            for concept in ("tool","boat","building","metal"):
                if concept not in self.words and self.rng.random()<0.1:
                    self.invent_word(concept)
            if "scribe" in self.roles and self.words:
                self.records.append(dict(self.words))
        return {"roles":dict(Counter(self.roles)),"words":self.words,
                "records":len(self.records)}
