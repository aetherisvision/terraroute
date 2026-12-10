"""Tests for the row-count-scaled OpenMP thread budget behind the gradient-boosting fits."""

from __future__ import annotations

import pytest
import sklearn.ensemble  # noqa: F401  -- loads the OpenMP runtime threadpoolctl reports on
from threadpoolctl import threadpool_limits

from terraroute.compute_threads import (
    MAX_AUTO_THREADS,
    MAX_FIT_THREADS_ENV,
    ROWS_PER_THREAD,
    available_cpus,
    current_openmp_threads,
    fit_thread_count,
    fit_threads,
    max_fit_threads_from_env,
)

# A wide outer limit so the host's own core count never decides these tests:
# OpenMP will accept a limit above the CPU count, and `available=` is injected.
_WIDE = 64


def test_available_cpus_is_at_least_one():
    assert available_cpus() >= 1


def test_fit_thread_count_scales_with_rows_and_never_drops_below_one():
    with threadpool_limits(limits=_WIDE, user_api="openmp"):
        assert fit_thread_count(0, available=_WIDE, environ={}) == 1
        assert fit_thread_count(ROWS_PER_THREAD - 1, available=_WIDE, environ={}) == 1
        assert fit_thread_count(ROWS_PER_THREAD, available=_WIDE, environ={}) == 1
        assert fit_thread_count(4 * ROWS_PER_THREAD, available=_WIDE, environ={}) == 4
        assert fit_thread_count(4 * ROWS_PER_THREAD + 1, available=_WIDE, environ={}) == 4
    with pytest.raises(ValueError):
        fit_thread_count(-1, available=_WIDE, environ={})


def test_fit_thread_count_is_capped_by_available_cpus():
    with threadpool_limits(limits=_WIDE, user_api="openmp"):
        assert fit_thread_count(100 * ROWS_PER_THREAD, available=3, environ={}) == 3
        assert fit_thread_count(100 * ROWS_PER_THREAD, available=1, environ={}) == 1


def test_fit_thread_count_never_asks_for_more_than_the_measured_safe_maximum():
    assert MAX_AUTO_THREADS < _WIDE
    with threadpool_limits(limits=_WIDE, user_api="openmp"):
        assert fit_thread_count(100 * ROWS_PER_THREAD, available=_WIDE, environ={}) == (
            MAX_AUTO_THREADS
        )


def test_fit_thread_count_never_exceeds_the_openmp_limit_already_in_force():
    with threadpool_limits(limits=5, user_api="openmp"):
        assert current_openmp_threads() == 5
        assert fit_thread_count(100 * ROWS_PER_THREAD, available=_WIDE, environ={}) == 5


def test_env_cap_lowers_the_count_but_never_raises_it():
    environ = {MAX_FIT_THREADS_ENV: "2"}
    with threadpool_limits(limits=_WIDE, user_api="openmp"):
        assert fit_thread_count(100 * ROWS_PER_THREAD, available=_WIDE, environ=environ) == 2
        # A small frame still gets one thread: the variable is a ceiling, not a setting.
        assert fit_thread_count(10, available=_WIDE, environ=environ) == 1


@pytest.mark.parametrize("raw", ["", "   "])
def test_env_cap_blank_means_unset(raw):
    assert max_fit_threads_from_env({MAX_FIT_THREADS_ENV: raw}) is None
    assert max_fit_threads_from_env({}) is None


def test_env_cap_accepts_a_padded_integer():
    assert max_fit_threads_from_env({MAX_FIT_THREADS_ENV: " 4 "}) == 4


@pytest.mark.parametrize("raw", ["abc", "0", "-3", "2.5"])
def test_env_cap_rejects_non_positive_or_non_integer_values(raw):
    with pytest.raises(ValueError, match=MAX_FIT_THREADS_ENV):
        max_fit_threads_from_env({MAX_FIT_THREADS_ENV: raw})


def test_fit_threads_context_limits_openmp_for_the_block_and_restores_after():
    with threadpool_limits(limits=_WIDE, user_api="openmp"):
        before = current_openmp_threads()
        assert before == _WIDE
        with fit_threads(ROWS_PER_THREAD) as threads:
            assert threads == 1
            assert current_openmp_threads() == 1
        assert current_openmp_threads() == before
