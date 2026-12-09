"""Planet systems: atmosphere circulation, ocean currents, tectonics, evolution."""
import math, random

class Atmosphere:
    def wind(self, lat):
        # Hadley/Ferrel/polar cells sign pattern
        return math.sin(3*math.pi*lat)
class Ocean:
    def current(self, lat, temp):
        return 0.5*math.cos(math.pi*lat) * (1 if temp>10 else -1)
class Tectonics:
    def __init__(self, seed=1):
        self.rng=random.Random(seed); self.plates=[self.rng.uniform(-1,1) for _ in range(7)]
    def step(self, years=1_000_000):
        self.plates=[p+self.rng.uniform(-.01,.01)*years/1e6 for p in self.plates]
        return self.plates
class Evolution:
    def __init__(self, seed=2):
        self.rng=random.Random(seed)
        self.pop=[self.rng.random() for _ in range(100)]
    def generation(self, env=0.5):
        scored=sorted(self.pop, key=lambda x:abs(x-env))[:50]
        self.pop=scored+[min(1,max(0,x+self.rng.gauss(0,.05))) for x in scored]
        return sum(self.pop)/len(self.pop)
