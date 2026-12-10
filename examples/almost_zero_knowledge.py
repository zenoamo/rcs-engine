"""Almost-zero-knowledge structural learning: public output only."""

from rcs.almost_zero_knowledge import learn_almost_zero_knowledge

train = (
    [("cup", "contains", "water")] * 8
    + [("box", "contains", "toy")] * 6
    + [("cat", "on", "mat")] * 2
)
test = [("jar", "contains", "jam")] * 7 + [("bird", "on", "branch")] * 3

transcript, _concept, _ds, _cs = learn_almost_zero_knowledge(
    train, test, ["contains", "on", "near"], threshold=0.5
)
print("dataset commitment:", transcript.dataset_commitment)
print("concept commitment:", transcript.concept_commitment)
print("held-out support >= threshold:", transcript.threshold_met)
print("leakage budget:", "; ".join(transcript.leakage))
