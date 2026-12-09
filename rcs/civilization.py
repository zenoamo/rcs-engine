"""Civilization emergence: many agents, material combination, knowledge sharing.

Technology is not a tree given in advance; it emerges from combining
materials and sharing discoveries across a population.
"""
import random
from collections import Counter

MATERIALS=["wood","stone","clay","ore","fiber","water","fire"]
COMBOS={tuple(sorted(k)):v for k,v in {
 ("clay","fire"):"pottery",("ore","fire"):"metal",("wood","fiber"):"rope",
 ("metal","wood"):"tool",("pottery","water"):"storage",
 ("tool","stone"):"building",("rope","wood"):"boat",
}.items()}

def simulate(agents=50, generations=100, seed=3):
    rng=random.Random(seed)
    knowledge=[set() for _ in range(agents)]
    for gen in range(generations):
        for i in range(agents):
            pool=MATERIALS+sorted(knowledge[i])
            a,b=rng.choice(pool),rng.choice(pool)
            result=COMBOS.get(tuple(sorted((a,b))))
            if result: knowledge[i].add(result)
            # share with neighbour
            j=rng.randrange(agents)
            knowledge[j]|=knowledge[i]
    total=set().union(*knowledge)
    return {"discovered":sorted(total),"agents_knowing_all":
            sum(1 for k in knowledge if k==total)}

if __name__=="__main__":
    print(simulate())
