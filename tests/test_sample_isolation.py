"""Synthetic-data runs must never use the real model name or the demo's Redis database."""

from pathlib import Path

from lbviral.config import sample_isolation_problem

REAL = Path("/repo/data")
SAMPLE = Path("/repo/data/_sample")


def test_real_run_is_not_a_sample():
    assert sample_isolation_problem(sample_flag=False, data_dir=REAL, model_name="viral_track", redis_db=0) is None


def test_isolated_sample_run_is_allowed():
    assert sample_isolation_problem(sample_flag=True, data_dir=SAMPLE, model_name="viral_track_sample",
                                    redis_db=1) is None


def test_sample_with_real_model_name_is_refused():
    msg = sample_isolation_problem(sample_flag=True, data_dir=SAMPLE, model_name="viral_track", redis_db=1)
    assert msg and "viral_track" in msg


def test_sample_writing_redis_db0_is_refused():
    msg = sample_isolation_problem(sample_flag=True, data_dir=SAMPLE, model_name="viral_track_sample", redis_db=0)
    assert msg and "database 0" in msg


def test_sample_gold_path_counts_even_without_the_flag():
    msg = sample_isolation_problem((SAMPLE / "gold",), sample_flag=False, data_dir=REAL,
                                   model_name="viral_track", redis_db=0)
    assert msg


def test_similar_folder_names_are_not_samples():
    for d in (Path("/Users/x/my_samples/data"), Path("/d/neg_sampled/data"), Path("/d/data_sample")):
        assert sample_isolation_problem(sample_flag=False, data_dir=d, model_name="viral_track", redis_db=0) is None
