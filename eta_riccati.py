"""Mathematical core shared by the music scripts.

Everything a script plays is derived from the objects of the article
"Riccati-Gamma Dynamics for Concavity and Asymptotics of Generalized
Dirichlet Eta Functions":

    eta_a(t)   = sum_{m>=0} (-1)^m (a m + 1)^(-t) = E[f_a(X_t)]   (Thm. 3.1)
    phi_a(t)   = eta_a'(t) / eta_a(t)            (Riccati field, Thm. 4.1)
    q_a(t)     = eta_a''(t) / eta_a(t) < 0       (forcing, Thm. 4.2)
    phi_a_e(t) = -q_a(t) / 2                     (reference curve, Prop. 5.4)

with f_a(x) = 1/(1+exp(-a x)) and (X_t) a standard Gamma process.
"""
from __future__ import annotations
import numpy as np

# [CORE-BEGIN]
def eta_derivative(t, a: float = 1.0, k: int = 0, M: int = 24, N: int = 36):
    """k-th derivative of eta_a at t > 0, accurate to about 1e-15.

    The first M terms are summed directly; the alternating tail is summed with
    the geometric-rate (3^-n) algorithm of Section 6. A plain partial sum must
    NOT be used: its error is about log(aN)^k (aN)^(-t) / 2, which for small t
    is larger than eta_a'' itself, even with N = 100000 terms.
    """
    t_arr = np.atleast_1d(np.asarray(t, dtype=float))
    m = np.arange(M + N)
    ln_base = np.log(a * m + 1.0)
    terms = (-ln_base) ** k * np.exp(-np.outer(t_arr, ln_base))
    res = terms[:, :M] @ ((-1.0) ** m[:M])
    v = terms[:, M:]
    tail = np.zeros_like(t_arr)
    for n in range(N):
        tail += v[:, 0] / 3.0 ** n
        v = v[:, :-1] - 2.0 * v[:, 1:]
    res = res + (-1.0) ** M * (2.0 / 3.0) * tail
    return res if res.size > 1 else float(res[0])


def eta_a(t, a: float = 1.0):
    return eta_derivative(t, a, 0)


def eta_a_prime(t, a: float = 1.0):
    return eta_derivative(t, a, 1)


def eta_a_double_prime(t, a: float = 1.0):
    return eta_derivative(t, a, 2)


# -------------------------------------------------
# 2. Riccati objects
# -------------------------------------------------
def phi_a(t, a: float = 1.0):
    return eta_a_prime(t, a) / eta_a(t, a)


def forcing_q_a(t, a: float = 1.0):
    return eta_a_double_prime(t, a) / eta_a(t, a)


def phi_a_prime(t, a: float = 1.0):
    return forcing_q_a(t, a) - phi_a(t, a) ** 2


def phi_asymptotic(t, a: float = 1.0):
    return np.log(a + 1.0) * ((a + 1.0) ** (-t))


def phi_a_e(t, a: float = 1.0):
    return -forcing_q_a(t, a) / 2.0
# [CORE-END]


# [MELODY-BEGIN]
def _to_unit(x):
    """Affine map of an array onto [-1, 1]."""
    return 2.0 * (x - x.min()) / (x.max() - x.min()) - 1.0


def riccati_gamma_line(num_notes: int, a: float = 1.0, phrase: int = 32,
                       t_max: float = 4.0, seed: int = 2026):
    """Melodic contour and fluctuation, both read off the article.

    Phrases alternate: eta_a(t) (strictly increasing, Thm. 4.2) makes the line
    rise, phi_a(t) (strictly decreasing, Prop. 5.1) makes it fall, so the line
    is a continuous sequence of arches with values in [-1, 1].
    The fluctuation is f_a(X_t) - eta_a(t) with X_t ~ Gamma(t, 1) drawn afresh
    for each note; it has mean zero by Thm. 3.1 and is divided by the standard
    deviation of f_a(X_t) (Monte Carlo estimate).
    """
    rng = np.random.default_rng(seed)
    tt = np.linspace(0.05, t_max, phrase)
    eta = eta_a(tt, a)
    rise, fall = _to_unit(eta), _to_unit(phi_a(tt, a))
    f_a = lambda x: 1.0 / (1.0 + np.exp(-a * x))
    sd = np.std(f_a(rng.gamma(tt, size=(20_000, phrase))), axis=0)
    contour, fluct = [], []
    for p in range(-(-num_notes // phrase)):
        contour.append(rise if p % 2 == 0 else fall)
        fluct.append((f_a(rng.gamma(tt)) - eta) / sd)
    return np.concatenate(contour)[:num_notes], np.concatenate(fluct)[:num_notes]


def nearest(pitch: float, allowed) -> int:
    """Element of `allowed` closest to `pitch`."""
    allowed = np.asarray(allowed)
    return int(allowed[np.argmin(np.abs(allowed - pitch))])
# [MELODY-END]


C_MAJOR_PC = (0, 2, 4, 5, 7, 9, 11)


def _pitches(pitch_classes, lo=48, hi=96):
    return [p for p in range(lo, hi) if p % 12 in pitch_classes]


def grid_melody(chords, a: float = 1.0, notes_per_measure: int = 8,
                center: float = 72.0, span: float = 8.0, colour: float = 2.5,
                seed: int = 2026):
    """MIDI melody with one list of chord tones per measure.

    Notes on the beat are chord tones, the others belong to C major.
    """
    n = len(chords) * notes_per_measure
    contour, fluct = riccati_gamma_line(n, a, phrase=4 * notes_per_measure, seed=seed)
    target = center + span * contour + colour * np.clip(fluct, -2.0, 2.0)
    out = np.zeros(n, dtype=int)
    for i in range(n):
        chord_pc = {c % 12 for c in chords[i // notes_per_measure]}
        out[i] = nearest(target[i], _pitches(chord_pc if i % 2 == 0 else C_MAJOR_PC))
    return out


def trapping_harmony(melody, chords, a: float = 2.0, notes_per_measure: int = 8):
    """Second voice whose frequency ratio to the melody is phi_a / phi_a_e.

    For a <= 2 this ratio is > 1 for every t > 0 (Prop. 5.4), so the harmony
    always stays below the melody; it tends to 2/log(a+1).
    """
    phrase = 4 * notes_per_measure
    tt = np.linspace(0.05, 4.0, phrase)
    interval = 12.0 * np.log2(phi_a(tt, a) / phi_a_e(tt, a))
    out = np.zeros(len(melody), dtype=int)
    for i, note in enumerate(melody):
        chord_pc = {c % 12 for c in chords[i // notes_per_measure]}
        below = [p for p in _pitches(chord_pc, lo=36) if p < note]
        out[i] = nearest(note - interval[i % phrase], below)
    return out
