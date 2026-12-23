"""A run that scored nothing must say so, without losing that week's ranking."""

import pandas as pd
import pytest

import check_sentiment
import generate_signals
from screener import PipelineOutput


def write_signals(tmp_path, scores):
    path = tmp_path / "latest_signals.csv"
    pd.DataFrame({"Ticker": [f"T{i}" for i in range(len(scores))], "Sentiment_Score": scores}).to_csv(path, index=False)
    return str(path)


def test_all_blank_fails(tmp_path, capsys):
    assert check_sentiment.main(write_signals(tmp_path, [None, None, None])) == 1
    assert "::error::None of the 3 candidates" in capsys.readouterr().out


@pytest.mark.parametrize("scores", [[0.0, None, None], [0.4, -0.2, None]])
def test_any_score_passes_and_zero_counts_as_a_score(tmp_path, scores):
    assert check_sentiment.main(write_signals(tmp_path, scores)) == 0


@pytest.mark.parametrize(
    ("argv", "score", "expect_error"),
    [([], None, True), ([], 0.0, False), (["--skip-sentiment"], None, False)],
)
def test_weekly_run_saves_the_ranking_and_reports_blank_sentiment(
    tmp_path, monkeypatch, capsys, argv, score, expect_error
):
    leaderboard = pd.DataFrame(
        {"Ticker": ["AAA"], "Close": [1.0], "Confidence": [40.0], "Sentiment_Score": [score], "Signal_Pool": ["long"]}
    ).astype({"Sentiment_Score": float})
    prices = pd.DataFrame({"AAA": [1.0]}, index=pd.DatetimeIndex(["2026-12-18"], name="Date"))
    monkeypatch.setattr(generate_signals, "run_pipeline", lambda **kwargs: PipelineOutput(leaderboard, prices))
    monkeypatch.setattr("sys.argv", ["generate_signals.py", *argv])
    for name in ("SIGNALS_PATH", "CANDIDATE_PRICES_PATH", "SIGNAL_HISTORY_PATH"):
        monkeypatch.setattr(generate_signals, name, str(tmp_path / name))

    generate_signals.main()  # must not raise SystemExit: the commit step comes next

    assert len(pd.read_csv(tmp_path / "SIGNAL_HISTORY_PATH")) == 1
    assert ("\n::error::" in capsys.readouterr().out) is expect_error
