"""A small world: gravity, terrain, water, day/night, objects, agents.

Deliberately minimal physics with rich consequences: falling, floating,
day/night cycles, hunger, and other agents moving in the same world.
"""
import random

class World:
    def __init__(self, width=40, height=20, seed=42):
        self.w, self.h = width, height
        self.rng = random.Random(seed)
        self.terrain = [self.rng.randint(2,6) for _ in range(width)]
        self.water_level = 3
        self.time = 0
        self.objects = [{"x": self.rng.randint(0,width-1), "y": height-1,
                         "kind": self.rng.choice(["stone","wood","food"])}
                        for _ in range(30)]
        self.agents = [{"x": self.rng.randint(0,width-1), "hunger": 0} for _ in range(3)]

    @property
    def is_day(self):
        return (self.time % 24) < 14

    def step(self):
        self.time += 1
        for o in self.objects:
            floor = self.terrain[o["x"]]
            floats = o["kind"]=="wood" and floor < self.water_level
            rest = self.water_level if floats else floor
            if o["y"] > rest:
                o["y"] -= 1
        for a in self.agents:
            a["hunger"] += 1
            a["x"] = max(0, min(self.w-1, a["x"] + self.rng.choice([-1,0,1])))
            for o in self.objects:
                if o["kind"]=="food" and o["x"]==a["x"] and a["hunger"]>5:
                    a["hunger"]=0; o["y"]=self.h-1; o["x"]=self.rng.randint(0,self.w-1)
        return self.time

    def run(self, steps=1000):
        for _ in range(steps):
            self.step()
        settled = sum(1 for o in self.objects if o["y"]<=max(self.terrain[o["x"]], self.water_level if o["kind"]=="wood" else 0))
        return {"time": self.time, "settled": settled, "objects": len(self.objects),
                "agents": len(self.agents), "day": self.is_day}
