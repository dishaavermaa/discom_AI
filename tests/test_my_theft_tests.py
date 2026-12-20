import pandas as pd

from discom_ai.features.meter_features import add_labels
from discom_ai.models.anomaly.train import precision_at_top


def test_precision_at_top():
    df = pd.DataFrame(
        {
            "week_start": ["2014-02-17"] * 4,
            "is_theft": [1, 0, 1, 0],
        }
    )
    scores = pd.Series([0.9, 0.8, 0.2, 0.1])
    result = precision_at_top(df, scores, fraction=0.5)

    assert result == 0.5


def test_labels_start_when_theft_starts():
    features = pd.DataFrame(
        {
            "meter_id": ["A", "A", "B"],
            "week_start": pd.to_datetime(["2013-01-07", "2013-03-04", "2013-03-04"]),
        }
    )
    labels = pd.DataFrame({"meter_id": ["A"], "theft_start_ts": pd.to_datetime(["2013-02-01"])})
    result = add_labels(features, labels)
    assert result["is_theft"].tolist() == [0, 1, 0]
