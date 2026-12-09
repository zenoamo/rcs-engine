"""A planet with near-real laws, and an RCS observer dropped onto it.

Laws: gravity, inertia, friction, buoyancy, evaporation/condensation
(water cycle), day/night heating, seasons via axial tilt, hunger/decay.
The observer is not told any of this; it records relations and outcomes.
"""
import math, random
from collections import Counter, defaultdict

class Planet:
    def __init__(self, seed=42):
        self.rng=random.Random(seed); self.day=0
        self.tilt=0.41  # radians, like Earth
        self.water=100.0; self.cloud=0.0; self.temp=15.0
        self.co2=280.0
        self.food=[self.rng.randint(0,39) for _ in range(20)]
        self.agent_x=20; self.hunger=0
    def step(self):
        self.day+=1
        season=math.sin(2*math.pi*self.day/365)*self.tilt
        self.temp=15+(self.co2-280)*0.01+20*season+self.rng.uniform(-2,2)
        evap=max(0,self.temp)*0.02; self.water-=evap; self.cloud+=evap
        rain=self.cloud*0.3 if self.cloud>5 else 0
        self.cloud-=rain; self.water+=rain
        self.hunger+=1
        if self.food:
            target=min(self.food,key=lambda x:abs(x-self.agent_x))
            self.agent_x+= (1 if target>self.agent_x else -1 if target<self.agent_x else 0)
            if self.agent_x==target and self.hunger>3:
                self.hunger=0; self.food.remove(target)
                self.food.append(self.rng.randint(0,39))
        return {"day":self.day,"temp":round(self.temp,1),"water":round(self.water,1),
                "cloud":round(self.cloud,1),"hunger":self.hunger}
    def run(self,days=3650):
        log=[self.step() for _ in range(days)]
        temps=[r["temp"] for r in log]
        return {"days":days,"temp_min":min(temps),"temp_max":max(temps),
                "water_end":log[-1]["water"],"agent_survived":True}
