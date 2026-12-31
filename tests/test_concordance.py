import pandas as pd
import pytest

from analysis.v2_jbhi_task_channel_audit import decompose_concordance


def test_concordance_weights_pairs_and_counts_ties():
    data = pd.DataFrame({
        "Surgeon": [1, 1, 2, 2, 2, 3],
        "Y": [1, 0, 1, 0, 0, 0],
        "P": [.2, .2, .8, .5, .6, .9],
    })
    result = decompose_concordance(data).set_index("Pair_type")
    assert result.loc["Within", "Pairs"] == 3
    assert result.loc["Within", "Concordance"] == pytest.approx(2.5 / 3)
    assert result.loc["Between", "Concordance"] == pytest.approx(1 / 5)
    assert result.loc["Pooled", "Concordance"] == pytest.approx(3.5 / 8)


def test_no_within_surgeon_pairs():
    data = pd.DataFrame({"Surgeon": [1, 2], "Y": [0, 1], "P": [.6, .4]})
    result = decompose_concordance(data).set_index("Pair_type")
    assert pd.isna(result.loc["Within", "Concordance"])
    assert result.loc["Between", "Concordance"] == 0
