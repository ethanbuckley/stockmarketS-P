"""
check_sentiment.py
==================
Exits with status 1 when no candidate in data/latest_signals.csv has a
sentiment score.

Some blanks are normal: a stock can have no headlines from the last week. All
of them blank means the news stage is broken.

generate_signals.py calls main() after writing the files and ignores the status:
the weekly workflow commits in a later step, so exiting there would lose that
week's ranking. The message still shows as an error on the GitHub Actions run page.
"""

import sys

import pandas as pd

from config import SIGNALS_PATH


def main(path: str = SIGNALS_PATH) -> int:
    scores = pd.read_csv(path)["Sentiment_Score"]
    n_scored = int(scores.notna().sum())  # 0.0 is a real, neutral score
    if n_scored == 0:
        # "::error::" makes GitHub Actions show the message on the run page.
        print(f"::error::None of the {len(scores)} candidates has a sentiment score. See the warnings in the run log.")
        return 1
    print(f"{n_scored} of {len(scores)} candidates have a sentiment score.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
