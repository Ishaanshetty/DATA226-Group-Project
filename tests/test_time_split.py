"""The time split leaves an embargo so no train/val label is computed from a later part."""

from datetime import date, timedelta

from lbviral.ml.train import time_split

WEEKS = [date(2026, 5, 18) + timedelta(weeks=i) for i in range(22)]


def weeks_of(df):
    return sorted({r.week for r in df.select("week").distinct().collect()})


def test_embargo_matches_label_horizon(spark):
    gold = spark.createDataFrame([(w, "t", 0) for w in WEEKS], "week date, track_key string, viral int")
    train, val, test, refit_extra, info = time_split(gold, 2, 2, embargo_weeks=2)
    tr, va, te, rx = weeks_of(train), weeks_of(val), weeks_of(test), weeks_of(refit_extra)
    assert te == WEEKS[-2:]                                  # Oct 5, Oct 12
    assert va == [WEEKS[-6], WEEKS[-5]]                      # Sep 7, Sep 14
    assert tr[-1] == WEEKS[-9]                               # Aug 17; Aug 24 + Aug 31 are the gap
    assert len(tr) == 14
    # a label looks 2 weeks ahead: the last train label ends before val, the last val label before test
    assert tr[-1] + timedelta(weeks=2) < va[0]
    assert va[-1] + timedelta(weeks=2) < te[0]
    assert rx == WEEKS[-8:-4] and rx[-1] + timedelta(weeks=2) < te[0]  # refit: train..val, never test labels
    assert info["embargo_weeks_n"] == 2 and info["test_range"] == f"{WEEKS[-2]}..{WEEKS[-1]}"


def test_zero_embargo_is_the_original_split(spark):
    gold = spark.createDataFrame([(w, "t", 0) for w in WEEKS], "week date, track_key string, viral int")
    train, val, test, refit_extra, _ = time_split(gold, 2, 2, embargo_weeks=0)
    assert weeks_of(test) == WEEKS[-2:] and weeks_of(val) == WEEKS[-4:-2]
    assert len(weeks_of(train)) == 18 and weeks_of(refit_extra) == weeks_of(val)
