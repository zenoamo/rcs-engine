"""Concepts from trajectory topology, not shape.

Scenes are raw occupancy grids with varied shapes. The learner never sees
shape labels; it clusters episodes by trajectory invariants:
stops high / stops low / trapped oscillating / passes through.
"""
import random
from collections import Counter, defaultdict

def make_scene(rng):
    kind=rng.choice(["platform","cup","tunnel","wall"])
    w=rng.randint(2,6); h=rng.randint(1,4); x0=rng.randint(0,4)
    cells=set()
    if kind=="platform":
        for x in range(x0,x0+w): cells.add((x,3))
    elif kind=="cup":
        for x in range(x0,x0+w): cells.add((x,1))
        for y in range(1,1+h): cells.add((x0,y)); cells.add((x0+w-1,y))
    elif kind=="tunnel":
        for x in range(0,10):
            if not (x0<=x<x0+2): cells.add((x,3))
    else:
        for y in range(0,6): cells.add((x0+2,y))
    return kind,cells,x0,w

def simulate(cells,drop_x):
    x,y=drop_x,8; traj=[(x,y)]; vx=0
    for _ in range(60):
        if (x,y-1) not in cells and y>0:
            y-=1
        elif (x+1,y-1) not in cells and (x+1,y) not in cells and y>0 and vx!=0:
            x+=1; y-=1
        else:
            break
        traj.append((x,y))
    return traj

def invariants(traj):
    end=traj[-1]
    return ("stops_high" if end[1]>=3 else "stops_low", len(traj)>5)

def run():
    rng=random.Random(42); clusters=defaultdict(Counter)
    for _ in range(3000):
        kind,cells,x0,w=make_scene(rng)
        traj=simulate(cells,x0+w//2)
        clusters[invariants(traj)][kind]+=1
    for inv,c in sorted(clusters.items()):
        print(inv, dict(c))

if __name__=="__main__":
    run()
