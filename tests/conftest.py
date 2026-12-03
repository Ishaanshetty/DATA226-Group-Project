import os

import pytest

os.environ.setdefault("SPARK_DRIVER_MEMORY", "1g")
os.environ.setdefault("SPARK_SHUFFLE_PARTITIONS", "4")


@pytest.fixture(scope="session")
def spark():
    from lbviral.spark import get_spark

    s = get_spark("lbviral-tests", master="local[2]")
    yield s
    s.stop()
