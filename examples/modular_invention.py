"""Compare invention with and without modular blueprint recombination."""
from rcs.modular_invention import compare

if __name__ == "__main__":
    for label, run in compare().items():
        print(label, "modules", run["module_count"], "reuses", run["module_reuses"])
        for row in run["history"]:
            print(row)
