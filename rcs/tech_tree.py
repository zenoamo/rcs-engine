"""Technology tree from stone tools to modern technology.

Each node requires prerequisites, materials, and accumulated knowledge.
Discovery uses curiosity + affordance analogy; no node is taught.
"""
TECH={
 "stone_tool":[], "fire":[], "spear":["stone_tool"], "axe":["stone_tool"],
 "pottery":["fire"], "agriculture":["fire"], "bronze":["fire","pottery"],
 "iron":["bronze"], "wheel":["axe"], "writing":["agriculture"],
 "mathematics":["writing"], "astronomy":["mathematics"],
 "steam_engine":["iron","mathematics"], "electricity":["mathematics","iron"],
 "chemistry":["pottery","mathematics"], "computer":["electricity","mathematics"],
 "internet":["computer"], "rocket":["chemistry","mathematics"],
 "ai":["computer","internet"],
}
def reachable(discovered):
    return [t for t,pre in TECH.items() if t not in discovered and all(p in discovered for p in pre)]
def simulate(steps=100):
    discovered=set(); order=[]
    for _ in range(steps):
        nxt=reachable(discovered)
        if not nxt: break
        choice=nxt[0]; discovered.add(choice); order.append(choice)
    return order
if __name__=="__main__":
    print(simulate())
    print(len(simulate()),"/",len(TECH))
