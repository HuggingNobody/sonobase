import pytest

from sonobase.schedule import WarmupCosineSchedule, warmup_cosine


def test_warmup_ramps_up():
    lrs = [warmup_cosine(s, warmup_steps=10, max_steps=100, base_lr=1.0) for s in range(10)]
    assert lrs == sorted(lrs)  # monotonically increasing during warm-up
    assert lrs[-1] == pytest.approx(1.0)


def test_peak_at_end_of_warmup():
    assert warmup_cosine(9, 10, 100, base_lr=2.0) == pytest.approx(2.0)


def test_cosine_decays_to_min():
    assert warmup_cosine(100, 10, 100, base_lr=1.0, min_lr=0.05) == pytest.approx(0.05)
    assert warmup_cosine(200, 10, 100, base_lr=1.0, min_lr=0.05) == pytest.approx(0.05)


def test_midpoint_is_between():
    mid = warmup_cosine(55, 10, 100, base_lr=1.0, min_lr=0.0)
    assert 0.0 < mid < 1.0


def test_schedule_object_matches_function():
    sched = WarmupCosineSchedule(1.0, 10, 100, min_lr=0.0)
    assert sched(42) == warmup_cosine(42, 10, 100, 1.0, 0.0)


def test_schedule_rejects_bad_warmup():
    with pytest.raises(ValueError):
        WarmupCosineSchedule(1.0, warmup_steps=200, max_steps=100)
