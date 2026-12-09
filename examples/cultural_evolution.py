"""Cumulative cultural evolution: imperfect transmission, forgetting, turnover."""
import random
from rcs.civilization import COMBOS, MATERIALS

def simulate(agents=50, generations=100, fidelity=0.9, forgetting=0.01, seed=3):
    rng=random.Random(seed)
    knowledge=[set() for _ in range(agents)]
    history=[]
    for gen in range(generations):
        for i in range(agents):
            pool=MATERIALS+sorted(knowledge[i])
            a,b=rng.choice(pool),rng.choice(pool)
            r=COMBOS.get(tuple(sorted((a,b))))
            if r: knowledge[i].add(r)
            # imperfect transmission
            j=rng.randrange(agents)
            for k in list(knowledge[i]):
                if rng.random()<fidelity: knowledge[j].add(k)
            # forgetting
            knowledge[i]={k for k in knowledge[i] if rng.random()>forgetting}
        # generational turnover: replace 10% with novices who learn from elders
        for _ in range(max(1,agents//10)):
            idx=rng.randrange(agents); elder=rng.randrange(agents)
            knowledge[idx]={k for k in knowledge[elder] if rng.random()<fidelity}
        history.append(len(set().union(*knowledge)))
    return history

if __name__=="__main__":
    for fid in (1.0,0.9,0.5,0.2):
        h=simulate(fidelity=fid)
        print("fidelity",fid,"final techs",h[-1],"peak",max(h))
