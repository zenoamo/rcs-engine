"""Phase 1 example from the design brief."""

from rcs.engine import RCSEngine


def main() -> None:
    engine = RCSEngine()

    engine.observe("A", "B")
    engine.observe("B", "C")
    engine.observe("C", "D")

    result = engine.solve_backward("D")
    print(result)


if __name__ == "__main__":
    main()
