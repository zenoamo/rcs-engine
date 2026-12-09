"""Near-Earth-level integrated simulation.

Couples: universe gravity, planet climate/seasons/water cycle, atmosphere,
ocean, tectonics, evolution, civilization with cumulative culture.
Honest scope: this is a coupled toy model with real mechanisms, not Earth.
"""
from rcs.planet import Planet
from rcs.planet_systems import Atmosphere, Ocean, Tectonics, Evolution
from rcs.civilization import simulate as civ_simulate

def run(years=1000):
    planet=Planet(); atm=Atmosphere(); ocean=Ocean()
    tec=Tectonics(); evo=Evolution()
    for year in range(years):
        planet.run(365)
        if year%100==0:
            tec.step(100_000)
            for _ in range(10): evo.generation(0.8)
    civ=civ_simulate(agents=100,generations=100)
    return {"years":years,"planet":planet.run(365),
            "wind_equator":round(atm.wind(0.1),3),
            "ocean_current":round(ocean.current(0.1,20),3),
            "plates":[round(p,2) for p in tec.plates],
            "trait":round(sum(evo.pop)/len(evo.pop),3),
            "civilization":civ}
if __name__=="__main__":
    print(run(100))
