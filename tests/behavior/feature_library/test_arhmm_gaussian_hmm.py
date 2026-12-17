"""The AR-HMM model at ``n_lags=0``, where it is a sticky Gaussian HMM, and the
fallbacks for a state with too little data.

These tests call the private numeric kernels of ``arhmm_model`` with fixed
parameters.
"""

from __future__ import annotations

import numpy as np
import pytest

# The kernels under test are private to ``arhmm_model``: the parity checks run
# them with fixed statistics, which no public entry point accepts.
from mosaic.behavior.feature_library.arhmm_model import (
    ARHMM,
    _REG,  # pyright: ignore[reportPrivateUsage]
    _build_design,  # pyright: ignore[reportPrivateUsage]
    _cholesky_all,  # pyright: ignore[reportPrivateUsage]
    _cholesky_stack,  # pyright: ignore[reportPrivateUsage]
    _e_step_seq_nb,  # pyright: ignore[reportPrivateUsage]
    _m_step_nb,  # pyright: ignore[reportPrivateUsage]
    fit_numba,
    predict_numba,
)


def _numpy_e_step(
    model: ARHMM,
    X: np.ndarray,
    A: np.ndarray,
    Q: np.ndarray,
    log_trans: np.ndarray,
    log_start: np.ndarray,
) -> tuple[float, dict[str, np.ndarray]]:
    """The numpy E-step of *model* on one sequence."""
    Q_cho, Q_logdet = _cholesky_all(Q)
    K, D = A.shape[0], A.shape[1]
    return model._e_step(  # pyright: ignore[reportPrivateUsage]
        [X], A, Q, Q_cho, Q_logdet, log_trans, log_start, K, D
    )


def _numpy_m_step(
    model: ARHMM, suff: dict[str, np.ndarray], K: int, D: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The numpy M-step of *model* on sufficient statistics."""
    return model._m_step(suff, K, D)  # pyright: ignore[reportPrivateUsage]


def _numpy_init_params(
    model: ARHMM, sequences: list[np.ndarray], K: int, D: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The numpy backend's initial parameters for *model*."""
    return model._init_params(  # pyright: ignore[reportPrivateUsage]
        sequences, K, D, seed
    )


def _random_params(
    K: int, D: int, nlags: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Valid random AR-HMM parameters (A, Q SPD, uniform trans/start)."""
    rng = np.random.default_rng(seed)
    dim_in = D * nlags + 1
    A = rng.standard_normal((K, D, dim_in)) * 0.3
    Q = np.empty((K, D, D))
    for k in range(K):
        M = rng.standard_normal((D, D))
        Q[k] = M @ M.T + np.eye(D)
    log_trans = np.log(np.full((K, K), 1.0 / K))
    log_start = np.log(np.full(K, 1.0 / K))
    return A, Q, log_trans, log_start


def _random_walk(T: int, D: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.standard_normal((T, D)) * 0.1, axis=0)


# --------------------------------------------------------------------------
# Gaussian HMM
# --------------------------------------------------------------------------


def _gaussian_hmm_walk(T: int, D: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A three-state Gaussian HMM sequence and its true states."""
    rng = np.random.default_rng(seed)
    means = np.array([[-4.0] * D, [0.0] * D, [4.0] * D])
    states = np.empty(T, dtype=np.int64)
    states[0] = 0
    for t in range(1, T):
        stay = rng.random() < 0.97
        states[t] = states[t - 1] if stay else rng.integers(0, 3)
    return means[states] + rng.standard_normal((T, D)) * 0.5, states


def _agreement(true: np.ndarray, found: np.ndarray) -> float:
    """The share of frames whose found state is the majority state of its true state."""
    hits = 0
    for state in np.unique(true):
        in_state = found[true == state]
        hits += int(np.bincount(in_state).max())
    return hits / len(true)


def test_the_bias_alone_is_the_input_at_zero_lags() -> None:
    X = _random_walk(30, 3, seed=20)
    design = _build_design(X, 0)
    assert design.shape == (30, 1)
    assert np.all(design == 1.0)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_a_gaussian_hmm_is_recovered_at_zero_lags(backend: str) -> None:
    D = 3
    X, states = _gaussian_hmm_walk(600, D, seed=21)
    if backend == "numpy":
        model = ARHMM(
            n_states=3, n_lags=0, n_iter=60, n_restarts=2, random_state=0
        ).fit([X.copy()])
        found = model.predict(X)
    else:
        model = fit_numba(
            [X.copy()],
            n_states=3,
            n_lags=0,
            n_iter=60,
            n_restarts=2,
            random_state=0,
        )
        found = predict_numba(model, X)

    assert model.A_ is not None
    assert model.A_.shape == (3, D, 1)
    assert len(found) == len(X)
    assert _agreement(states, found) >= 0.95
    means = np.sort(model.A_[:, 0, 0])
    assert np.allclose(means, [-4.0, 0.0, 4.0], atol=0.4)


def test_the_backends_agree_on_a_gaussian_hmm() -> None:
    D = 3
    seqs = [
        _gaussian_hmm_walk(400, D, seed=22)[0],
        _gaussian_hmm_walk(350, D, seed=23)[0],
    ]
    m_np = ARHMM(n_states=3, n_lags=0, n_iter=40, n_restarts=1, random_state=7).fit(
        [s.copy() for s in seqs]
    )
    m_nb = fit_numba(
        [s.copy() for s in seqs],
        n_states=3,
        n_lags=0,
        n_iter=40,
        n_restarts=1,
        random_state=7,
    )

    assert m_np.A_ is not None and m_nb.A_ is not None
    assert m_np.Q_ is not None and m_nb.Q_ is not None
    assert np.allclose(m_np.A_, m_nb.A_, rtol=1e-5, atol=1e-6)
    assert np.allclose(m_np.Q_, m_nb.Q_, rtol=1e-5, atol=1e-6)
    for seq in seqs:
        assert np.array_equal(m_np.predict(seq), predict_numba(m_nb, seq))


def test_the_primitives_agree_at_zero_lags() -> None:
    K, D, nlags = 4, 3, 0
    dim_in = D * nlags + 1
    A, Q, log_trans, log_start = _random_params(K, D, nlags, seed=24)
    X = _random_walk(200, D, seed=25)
    x_in = np.ascontiguousarray(_build_design(X, nlags))
    x_out = np.ascontiguousarray(X[nlags:])
    L, logdet = _cholesky_stack(Q)

    model = ARHMM(n_states=K, n_lags=nlags, sticky_weight=100.0, random_state=1)
    ll_np, suff = _numpy_e_step(model, X, A, Q, log_trans, log_start)
    ll_nb, soi, sii, _, gs, _, _ = _e_step_seq_nb(
        x_in, x_out, A, L, logdet, log_trans, log_start, K, D, dim_in
    )
    assert ll_np == pytest.approx(ll_nb, rel=1e-8)
    assert np.allclose(suff["S_out_in"], soi, rtol=1e-8, atol=1e-8)
    assert np.allclose(suff["S_in_in"], sii, rtol=1e-8, atol=1e-8)
    assert np.allclose(suff["gamma_sum"], gs, rtol=1e-8, atol=1e-8)

    A_np, Q_np, _, _ = _numpy_m_step(model, suff, K, D)
    A_nb, Q_nb, _, _ = _m_step_nb(
        suff["S_out_in"],
        suff["S_in_in"],
        suff["S_out_out"],
        suff["gamma_sum"],
        suff["xi_sum"],
        suff["start_sum"],
        K,
        D,
        dim_in,
        100.0,
        _REG,
    )
    assert np.allclose(A_np, A_nb, rtol=1e-8, atol=1e-8)
    assert np.allclose(Q_np, Q_nb, rtol=1e-8, atol=1e-8)


def test_every_row_gets_a_state_at_zero_lags_on_both_backends() -> None:
    X, _ = _gaussian_hmm_walk(120, 2, seed=26)
    model = ARHMM(n_states=3, n_lags=0, n_iter=20, random_state=0).fit([X])

    assert len(model.predict(X)) == len(X)
    assert len(predict_numba(model, X)) == len(X)
    assert np.array_equal(model.predict(X), predict_numba(model, X))


# --------------------------------------------------------------------------
# States with too little data
# --------------------------------------------------------------------------


def _dead_state_stats(
    K: int, D: int, dim_in: int, dead: tuple[int, ...]
) -> dict[str, np.ndarray]:
    """Sufficient statistics of a fit in which the states of *dead* hold no frames."""
    rng = np.random.default_rng(30)
    gamma_sum = np.full(K, 50.0)
    gamma_sum[list(dead)] = 0.0
    S_in_in = np.empty((K, dim_in, dim_in))
    S_out_in = rng.standard_normal((K, D, dim_in))
    S_out_out = np.empty((K, D, D))
    for k in range(K):
        M = rng.standard_normal((dim_in, dim_in))
        S_in_in[k] = M @ M.T + 50.0 * np.eye(dim_in)
        N = rng.standard_normal((D, D))
        S_out_out[k] = N @ N.T + 50.0 * np.eye(D)
    return {
        "S_out_in": S_out_in,
        "S_in_in": S_in_in,
        "S_out_out": S_out_out,
        "gamma_sum": gamma_sum,
        "xi_sum": np.ones((K, K)),
        "start_sum": np.ones(K),
    }


def _numba_m_step(
    suff: dict[str, np.ndarray], K: int, D: int, dim_in: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return _m_step_nb(
        suff["S_out_in"],
        suff["S_in_in"],
        suff["S_out_out"],
        suff["gamma_sum"],
        suff["xi_sum"],
        suff["start_sum"],
        K,
        D,
        dim_in,
        100.0,
        _REG,
    )


@pytest.mark.parametrize("D", [1, 3])
def test_a_dead_state_at_zero_lags_gets_a_zero_bias_on_both_backends(D: int) -> None:
    K, dim_in = 5, 1
    suff = _dead_state_stats(K, D, dim_in, dead=(2, 4))
    model = ARHMM(n_states=K, n_lags=0, sticky_weight=100.0)

    A_np, Q_np, _, _ = _numpy_m_step(model, suff, K, D)
    A_nb, Q_nb, _, _ = _numba_m_step(suff, K, D, dim_in)

    assert A_np.shape == A_nb.shape == (K, D, 1)
    for dead in (2, 4):
        assert np.all(A_np[dead] == 0.0)
        assert np.all(A_nb[dead] == 0.0)
        assert np.array_equal(Q_np[dead], np.eye(D))
        assert np.array_equal(Q_nb[dead], np.eye(D))
    assert np.allclose(A_np, A_nb, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("n_lags", [1, 2])
def test_a_dead_state_with_lags_keeps_the_identity_regression(n_lags: int) -> None:
    K, D = 4, 3
    dim_in = D * n_lags + 1
    suff = _dead_state_stats(K, D, dim_in, dead=(1, 3))
    model = ARHMM(n_states=K, n_lags=n_lags, sticky_weight=100.0)

    A_np, Q_np, _, _ = _numpy_m_step(model, suff, K, D)
    A_nb, Q_nb, _, _ = _numba_m_step(suff, K, D, dim_in)

    expected = np.zeros((D, dim_in))
    expected[:, :D] = 0.9 * np.eye(D)
    for dead in (1, 3):
        assert np.array_equal(A_np[dead], expected)
        assert np.array_equal(A_nb[dead], expected)
        assert np.array_equal(Q_np[dead], np.eye(D))
        assert np.array_equal(Q_nb[dead], np.eye(D))


def test_the_last_dead_state_at_zero_lags_leaves_the_other_states_alone() -> None:
    K, D, dim_in = 4, 3, 1
    suff = _dead_state_stats(K, D, dim_in, dead=(K - 1,))
    model = ARHMM(n_states=K, n_lags=0, sticky_weight=100.0)

    A_np, _, _, _ = _numpy_m_step(model, suff, K, D)
    A_nb, _, _, _ = _numba_m_step(suff, K, D, dim_in)

    assert np.allclose(A_nb[: K - 1], A_np[: K - 1], rtol=1e-8, atol=1e-8)
    assert np.all(A_nb[K - 1] == 0.0)


@pytest.mark.parametrize("n_lags", [0, 1])
def test_a_cluster_with_too_few_frames_starts_from_the_fallback(n_lags: int) -> None:
    D, K = 3, 6
    model = ARHMM(n_states=K, n_lags=n_lags, random_state=3)
    sequences = [_random_walk(K + n_lags, D, seed=31)]

    A, Q, _, _ = _numpy_init_params(model, sequences, K, D, seed=0)

    expected = np.zeros((D, D * n_lags + 1))
    if n_lags:
        expected[:, :D] = 0.9 * np.eye(D)
    assert A.shape == (K, D, D * n_lags + 1)
    for k in range(K):
        assert np.array_equal(A[k], expected)
        assert np.array_equal(Q[k], np.eye(D))
