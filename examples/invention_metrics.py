"""Measure invention speed, facilitation, and acceleration separately."""
from rcs.invention_metrics import measure

if __name__ == "__main__":
    for label, summary in measure().items():
        print(label)
        for key, value in summary.items():
            if key != "runs":
                print(key, value)
