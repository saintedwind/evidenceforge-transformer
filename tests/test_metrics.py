import math

import pytest

from evidenceforge.benchmark import metrics


@pytest.mark.parametrize(
    ("ranking", "expected"),
    [
        (["high", "low"], 1.0),
        (["unjudged"], 0.0),
        (["unjudged", "high"], (3 / math.log2(3)) / (3 + 1 / math.log2(3))),
    ],
)
def test_negative_grades_have_zero_gain_but_keep_their_rank(ranking, expected):
    judgments = {"q": {"high": 2, "low": 1, "unjudged": -1}}
    scores = metrics({"q": ranking}, judgments)
    assert scores["ndcg@10"] == pytest.approx(expected)
