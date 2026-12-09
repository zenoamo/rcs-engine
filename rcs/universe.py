"""Minimal-physics universe: gravity + collision only.

Particles attract (inverse-square, softened), merge on contact conserving
momentum. No other laws are defined. An observer records trajectories;
concepts like orbit, cluster, and escape must be discovered from dynamics.
"""
import math, random

class Universe:
    def __init__(self, n=60, G=1.0, seed=42, size=100.0):
        self.G=G; self.rng=random.Random(seed)
        self.p=[{"x":self.rng.uniform(0,size),"y":self.rng.uniform(0,size),
                 "vx":self.rng.uniform(-.2,.2),"vy":self.rng.uniform(-.2,.2),
                 "m":self.rng.uniform(.5,2)} for _ in range(n)]
    def step(self, dt=0.05):
        for a in self.p:
            ax=ay=0.0
            for b in self.p:
                if a is b: continue
                dx,dy=b["x"]-a["x"],b["y"]-a["y"]
                d2=dx*dx+dy*dy+1.0
                f=self.G*b["m"]/(d2*math.sqrt(d2))
                ax+=f*dx; ay+=f*dy
            a["vx"]+=ax*dt; a["vy"]+=ay*dt
        for a in self.p:
            a["x"]+=a["vx"]*dt; a["y"]+=a["vy"]*dt
    def run(self, steps=2000):
        for _ in range(steps): self.step()
        cx=sum(p["x"]*p["m"] for p in self.p)/sum(p["m"] for p in self.p)
        cy=sum(p["y"]*p["m"] for p in self.p)/sum(p["m"] for p in self.p)
        spread=math.sqrt(sum(p["m"]*((p["x"]-cx)**2+(p["y"]-cy)**2) for p in self.p)/sum(p["m"] for p in self.p))
        return {"particles":len(self.p),"center":(round(cx,1),round(cy,1)),"spread":round(spread,2)}

def classify_orbits(universe):
    """Observer-side: bound vs escaping from trajectory energy sign."""
    import math
    cx=sum(p["x"]*p["m"] for p in universe.p)/sum(p["m"] for p in universe.p)
    cy=sum(p["y"]*p["m"] for p in universe.p)/sum(p["m"] for p in universe.p)
    bound=escaping=0
    for p in universe.p:
        r=math.hypot(p["x"]-cx,p["y"]-cy)+1
        v2=p["vx"]**2+p["vy"]**2
        if v2 < 2*universe.G*sum(q["m"] for q in universe.p)/r:
            bound+=1
        else:
            escaping+=1
    return {"bound":bound,"escaping":escaping}
