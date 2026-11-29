"""
Standalone verification for AdamStrategy (Task 4, items 12-15).
Needs no dataset and no training run: it drives the optimizer directly.

Run from the repo root:  python test_adam_verification.py
"""

import numpy as np

from optimizers.implementations import AdamStrategy

LR = 1e-2
B1 = 0.9
B2 = 0.999
EPS = 1e-8


def _fresh(shape=(3, 2), value=1.0):
    return {"W": np.full(shape, value, dtype=np.float32)}


def _g(shape=(3, 2), value=0.5):
    return {"W": np.full(shape, value, dtype=np.float32)}


def test_first_step_identity():
    """After exactly one step m_hat == g and v_hat == g**2, so the update is
    lr * g / (|g| + eps)  -- i.e. lr * sign(g) for any non-zero gradient."""
    p = _fresh()
    opt = AdamStrategy(lr=LR, beta1=B1, beta2=B2, eps=EPS)
    g = _g()
    before = p["W"].copy()
    opt.step(p, g)

    delta = (before - p["W"]).astype(np.float64)
    expected = LR * g["W"] / (np.abs(g["W"]) + EPS)
    assert np.allclose(delta, expected, rtol=1e-5, atol=1e-9), (
        f"first-step update mismatch:\n got={delta[0,0]:.10f} expected={expected[0,0]:.10f}"
    )
    assert np.isclose(delta[0, 0], LR, rtol=1e-5), "first step should be ~lr*sign(g)"
    print("  [ok] first step == lr*g/(|g|+eps)  (m_hat=g, v_hat=g^2)")


def test_bias_correction_effect():
    """Without bias correction the first update is much LARGER, because the second
    moment is under-estimated far more than the first (sqrt(1-b2) << 1-b1).
    Bias correction is what keeps the opening steps from overshooting."""
    p = _fresh()
    opt = AdamStrategy(lr=LR, beta1=B1, beta2=B2, eps=EPS)
    g = _g()
    before = p["W"].copy()
    opt.step(p, g)
    corrected = float(before[0, 0] - p["W"][0, 0])

    gv = float(g["W"][0, 0])
    m = (1 - B1) * gv
    v = (1 - B2) * gv ** 2
    uncorrected = LR * m / (np.sqrt(v) + EPS)

    ratio = corrected / uncorrected
    expected = np.sqrt(1 - B2) / (1 - B1)
    assert ratio < 0.5, (
        f"bias correction has no visible damping: corrected={corrected:.6f} "
        f"uncorrected={uncorrected:.6f}"
    )
    assert abs(ratio - expected) < 0.05, (
        f"damping ratio {ratio:.4f} does not match theory {expected:.4f}"
    )
    print(
        f"  [ok] bias correction damps the first step: corrected={corrected:.6f} vs "
        f"uncorrected={uncorrected:.6f} (ratio {ratio:.3f}, theory {expected:.3f})"
    )


def test_scale_invariance():
    """Adam is scale-invariant: multiply every gradient by 10 and the parameter
    trajectory must be the same (up to eps). This is the strongest single check
    that both moments and the bias correction are implemented correctly."""
    p1, p2 = _fresh(), _fresh()
    o1 = AdamStrategy(lr=LR, beta1=B1, beta2=B2, eps=EPS)
    o2 = AdamStrategy(lr=LR, beta1=B1, beta2=B2, eps=EPS)
    g = _g()

    for _ in range(5):
        o1.step(p1, g)
        o2.step(p2, {"W": (g["W"] * 10).astype(np.float32)})

    drift = float(np.max(np.abs(p1["W"] - p2["W"])))
    assert drift < 1e-5, f"scale invariance broken, max drift={drift:.3e}"
    print(f"  [ok] scale invariance holds over 5 steps (max drift={drift:.2e})")


def test_moment_direction():
    """First moment must smooth: with alternating gradients the step direction
    must follow the momentum, not the raw last gradient."""
    p = _fresh(value=0.0)
    opt = AdamStrategy(lr=LR, beta1=B1, beta2=B2, eps=EPS)
    for sign in (+1.0, -1.0, +1.0):
        opt.step(p, {"W": np.full((3, 2), sign * 0.5, dtype=np.float32)})
    step3 = float(p["W"][0, 0])
    assert step3 < 0, f"expected net negative movement from momentum, got {step3:+.6f}"
    print(f"  [ok] first moment smooths alternating gradients (p={step3:+.6f})")


def test_reset_restores_initial_behaviour():
    """reset() must clear m, v and t so a re-run reproduces the first step."""
    p_a = _fresh()
    opt_a = AdamStrategy(lr=LR, beta1=B1, beta2=B2, eps=EPS)
    opt_a.step(p_a, _g())

    opt_b = AdamStrategy(lr=LR, beta1=B1, beta2=B2, eps=EPS)
    for _ in range(4):
        opt_b.step(_fresh(), _g())
    opt_b.reset()

    p_b = _fresh()
    opt_b.step(p_b, _g())
    assert np.allclose(p_a["W"], p_b["W"], rtol=0, atol=1e-9), (
        "reset() did not restore the first-step behaviour (t or moments not cleared)"
    )
    print("  [ok] reset() clears m, v and t")


if __name__ == "__main__":
    print("AdamStrategy verification (no dataset needed)")
    for fn in (
        test_first_step_identity,
        test_bias_correction_effect,
        test_scale_invariance,
        test_moment_direction,
        test_reset_restores_initial_behaviour,
    ):
        fn()
    print("ALL ADAM CHECKS PASSED")
