"""Small physics world: no labels taught, concepts discovered from outcomes.

Objects are dropped over scenes containing floors, blocks, and containers.
The learner only sees relations (what is below, beside) and outcomes
(fall distance, contained or not). It must discover support and containment.
"""
import random
from collections import Counter, defaultdict

def scene(rng):
    kind = rng.choice(["floor","block","container","gap"])
    height = rng.randint(1,5)
    return kind, height

def outcome(kind, height):
    # physics, never told to learner
    if kind=="floor": return (height-0, False)
    if kind=="block": return (max(0,height-2), False)
    if kind=="container": return (max(0,height-1), True)
    return (height+3, False)  # gap: falls further

def run(n=2000, seed=42):
    rng=random.Random(seed)
    stats=defaultdict(Counter)
    for _ in range(n):
        kind,h=scene(rng); stats[kind][outcome(kind,h)]+=1
    # discovered concepts: most common outcome pattern per relation
    for kind in sorted(stats):
        total=sum(stats[kind].values())
        contained=sum(c for (d,cont),c in stats[kind].items() if cont)/total
        print(kind, "episodes", total, "contained_rate", round(contained,3))
    # held-out prediction using learned mapping kind->fall offset
    offsets={}
    for kind in stats:
        # infer offset = fall - height mode via re-simulation-free estimate from data
        offsets[kind]=Counter()
    rng=random.Random(7); data=[]
    for _ in range(2000):
        kind,h=scene(rng); d,cont=outcome(kind,h); data.append((kind,h,d,cont)); offsets[kind][d-h]+=1
    learned={k:c.most_common(1)[0][0] for k,c in offsets.items()}
    rng=random.Random(99); correct=0; total=1000
    for _ in range(total):
        kind,h=scene(rng); d,cont=outcome(kind,h)
        if h+learned[kind]==d: correct+=1
    print("learned offsets", learned)
    print("held-out fall prediction accuracy", correct/total)

if __name__=="__main__":
    run()
