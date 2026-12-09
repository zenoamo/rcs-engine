"""Crafting discovery with curiosity bonus and affordance similarity.

Unobserved pairs get a curiosity bonus. Materials with similar dynamics
signatures (hard, sharp, long...) support analogical inference to
unobserved combinations.
"""
import random
from collections import Counter

SIGNATURES={
    "wood":{"hard":0.4,"long":0.9,"sharp":0.1},
    "stone":{"hard":0.9,"long":0.2,"sharp":0.6},
    "plank":{"hard":0.5,"long":0.9,"sharp":0.2},
    "flint":{"hard":0.8,"long":0.1,"sharp":0.9},
}
RECIPES={("stone","wood"):"axe",("wood","wood"):"plank",
         ("stone","stone"):"wall",("plank","plank"):"box",
         ("flint","wood"):"spear"}

def similarity(a,b):
    sa,sb=SIGNATURES[a],SIGNATURES[b]
    return 1-sum(abs(sa[k]-sb[k]) for k in sa)/len(sa)

def discover(steps=200, seed=5):
    rng=random.Random(seed); tried=Counter(); found={}
    materials=list(SIGNATURES)
    for _ in range(steps):
        pairs=[(a,b) for a in materials for b in materials]
        # curiosity: prefer unobserved pairs; affordance: prefer pairs
        # similar to known successful recipes
        def score(pair):
            key=tuple(sorted(pair))
            bonus=2.0 if tried[key]==0 else 0.0
            analog=0.0
            for known in found:
                analog=max(analog, similarity(pair[0],known[0])*similarity(pair[1],known[1]))
            return bonus+analog+rng.random()*0.1
        pair=max(pairs,key=score); key=tuple(sorted(pair)); tried[key]+=1
        if key in RECIPES: found[key]=RECIPES[key]
    return found

if __name__=="__main__":
    print(discover())
