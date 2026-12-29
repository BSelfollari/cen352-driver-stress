"""Experience-scaled linear stress model (sklearn-compatible).

EDA showed that stress_index follows
    stress = m[experience] * (b0 + b . x) + c[experience] + Gaussian noise
where x = (traffic_density, horn_events_per_min, avg_speed, signal_wait_time,
road_quality_score), m = (Beginner, Intermediate=1, Expert) and
c = (Beginner, Intermediate=0, Expert) is a small additive offset.
weather_condition has no measurable effect. The model has only 10 parameters
and reaches the noise floor, so it is also very robust on the private test set.
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.base import BaseEstimator, RegressorMixin

NUM_COLS = ["traffic_density", "horn_events_per_min", "avg_speed",
            "signal_wait_time", "road_quality_score"]
EXP_MAP = {"Beginner": 0, "Intermediate": 1, "Expert": 2}
RAW_COLS = NUM_COLS + ["weather_condition", "driver_experience_level"]


class ExperienceScaledLinear(BaseEstimator, RegressorMixin):
    """y = m[exp] * (b0 + X @ b) + c[exp], fitted jointly by non-linear least squares."""

    def __init__(self, clip=(0.0, 100.0), symmetric=False):
        self.clip = clip
        self.symmetric = symmetric      # True: multipliers 1+d and 1-d, offsets -o and +o (8 numbers instead of 10)

    def _split(self, X):
        X = pd.DataFrame(X)
        return X[NUM_COLS].to_numpy(float), X["driver_experience_level"].map(EXP_MAP).to_numpy(int)

    def _predict(self, th, Xn, e):
        m = np.array([th[6], 1.0, th[7]])[e]
        c = np.array([th[8], 0.0, th[9]])[e]
        return m * (th[0] + Xn @ th[1:6]) + c

    def _ten(self, q):
        # the solver may learn a shorter list of numbers; this turns it into the 10 numbers of the formula
        if self.symmetric:
            return np.r_[q[:6], 1 + q[6], 1 - q[6], q[7], -q[7]]
        return q

    def fit(self, X, y):
        Xn, e = self._split(X)
        y = np.asarray(y, float)
        # start from an ordinary linear fit, then refine the multipliers
        A = np.c_[np.ones(len(Xn)), Xn]
        b = np.linalg.lstsq(A, y, rcond=None)[0]
        th0 = np.r_[b, 0.2, -1.0] if self.symmetric else np.r_[b, 1.15, 0.8, 0.0, 0.0]
        self.params_ = self._ten(least_squares(lambda t: self._predict(self._ten(t), Xn, e) - y, th0).x)
        return self

    def predict(self, X):
        Xn, e = self._split(X)
        p = self._predict(self.params_, Xn, e)
        return np.clip(p, *self.clip) if self.clip else p

    def describe(self):
        t = self.params_
        out = {"intercept": t[0], **dict(zip(NUM_COLS, t[1:6]))}
        out.update({"mult_Beginner": t[6], "mult_Intermediate": 1.0, "mult_Expert": t[7],
                    "offset_Beginner": t[8], "offset_Intermediate": 0.0, "offset_Expert": t[9]})
        return out

    @classmethod
    def from_params(cls, d):
        """Rebuild a fitted model from results/parameters.json (no pickle needed)."""
        m = cls()
        m.params_ = np.array([d["intercept"], *[d[c] for c in NUM_COLS],
                              d["mult_Beginner"], d["mult_Expert"],
                              d["offset_Beginner"], d["offset_Expert"]])
        return m
