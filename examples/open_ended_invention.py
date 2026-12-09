"""Discover building/machine/tool-like structures without a tech tree."""
from rcs.invention import invent

if __name__ == "__main__":
    for capability, result in sorted(invent().items()):
        print(f"{capability:16} {result['score']:.3f}  {result['design']}")
