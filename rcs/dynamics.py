"""Trajectory-topology concepts, local geometry chunking, boundary search.

Concepts are equivalence classes of trajectories under perturbation, not
shapes. Local relative-coordinate patterns are chunked by frequency and
predictive value. Active intervention probes near predicted boundaries.
"""
from collections import Counter, defaultdict
import random

def local_chunks(cells, radius=1):
    """Chunk recurring local relative-coordinate patterns."""
    chunks=Counter()
    for (x,y) in cells:
        pat=tuple(sorted((dx,dy) for dx in range(-radius,radius+1)
                          for dy in range(-radius,radius+1)
                          if (x+dx,y+dy) in cells))
        chunks[pat]+=1
    return chunks

def trajectory(cells, x, y=8):
    traj=[(x,y)]
    for _ in range(80):
        if y>0 and (x,y-1) not in cells:
            y-=1
        else:
            break
        traj.append((x,y))
    return traj

def topology_signature(cells, x):
    """Invariants under small perturbations of drop position."""
    ends=[trajectory(cells,x+dx)[-1] for dx in (-1,0,1)]
    heights=[e[1] for e in ends]
    return {
        "stop_height": heights[1],
        "stable": max(heights)-min(heights)==0,
        "basin_width": sum(1 for h in heights if h==heights[1]),
    }

def boundary_search(cells, xs):
    """Active intervention: probe where signature changes between neighbours."""
    sigs={x:topology_signature(cells,x) for x in xs}
    boundaries=[]
    for a,b in zip(xs,xs[1:]):
        if sigs[a]["stop_height"]!=sigs[b]["stop_height"]:
            boundaries.append((a,b))
    return sigs,boundaries
