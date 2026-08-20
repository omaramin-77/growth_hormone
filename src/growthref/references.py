"""The three growth references -- WHO 2006, a pooled age-and-sex reference fitted to the training
data, and the conditional reference -- behind one fit / predict_quantiles interface, plus the
conditional z-score derived from them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from growthref import who_lms

#: Quantile grid. Denser in the tails than a uniform grid of the same size, because the
#: reclassification cut-point (-2 z, the 2.3rd centile) and the screening question both live
#: there, while the middle of the distribution contributes little to either. Deviation from the
#: pre-registered uniform 0.01..0.99 step-0.01 grid recorded in DEVIATIONS D17.
TAU_GRID: np.ndarray = np.array([
    0.010, 0.020, 0.030, 0.050, 0.075, 0.100, 0.150, 0.200, 0.250,
    0.300, 0.350, 0.400, 0.450, 0.500, 0.550, 0.600, 0.650, 0.700, 0.750,
    0.800, 0.850, 0.900, 0.925, 0.950, 0.970, 0.980, 0.990,
])

#: Height is recorded to the nearest 0.1 cm (MR16 sec 3.3 p.26, quoted in
#: docs/quality_criteria.md). Two predicted quantiles lying closer together than the recording
#: precision are not distinguishable by the data, so :func:`chaz` treats any segment narrower
#: than this as exactly this wide. Without the floor, a segment of width ~1e-6 cm produces a
#: z-space slope of ~1e5 per cm and a single child can score cHAZ in the thousands — observed as
#: cHAZ up to +2368 before this was applied (DEVIATIONS D19).
MIN_SEGMENT_CM = 0.1

#: Categorical covariates. Encoded as ordered integer codes fitted on the TRAINING data only;
#: a category unseen at training time becomes -1 rather than silently mapping onto a seen one.
CATEGORICAL = ("country_iso3", "region", "urban_rural", "wealth_quintile",
               "mother_edu_level2", "mother_edu_level3", "mother_edu_level4", "child_sex")


def rearrange(quantiles: np.ndarray) -> np.ndarray:
    """Enforce monotonicity in tau by sorting each row (Chernozhukov et al. rearrangement).

    Quantile regressions fitted independently per tau can cross, especially in sparse regions.
    Sorting is the standard monotonisation and never worsens the pinball loss.
    """
    return np.sort(quantiles, axis=1)


def chaz(observed: np.ndarray, quantiles: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Conditional z-score: the observed height's position in its predicted distribution.

    ``cHAZ = Phi^-1(F_hat(y | x))``, evaluated by interpolating the predicted quantiles.

    The interpolation is done **in z-space**: the predicted quantiles ``q_k`` are paired with
    ``z_k = Phi^-1(tau_k)`` and ``cHAZ`` is a piecewise-linear function of the observed height
    through those knots. Two consequences make this the right choice here:

    * if the conditional distribution really is Gaussian, ``cHAZ`` is recovered exactly rather
      than approximately, so the grid's coarseness costs nothing in the common case;
    * **extrapolation beyond the outermost quantile is linear in z**, i.e. the tail is continued
      with the local scale implied by the two outermost knots. This is the honest tail rule for a
      quantity that is itself defined on the z-scale, and it keeps cHAZ finite, monotone and
      continuous without clipping. Clipping would have distorted exactly the tail the
      reclassification analysis lives in.

    The fraction of children falling outside the grid is reported by the evaluation code
    (:mod:`growthref.evaluate`) rather than being hidden.
    """
    q = rearrange(np.asarray(quantiles, dtype=float))
    z_knots = norm.ppf(np.asarray(taus, dtype=float))
    y = np.asarray(observed, dtype=float)
    n, k = q.shape
    out = np.full(n, np.nan)

    valid = ~np.isnan(y) & ~np.isnan(q).any(axis=1)
    if not valid.any():
        return out
    yv, qv = y[valid], q[valid]

    # Index of the knot immediately below each observation.
    idx = np.clip((qv[:, None, :] <= yv[:, None, None]).sum(axis=2)[:, 0] - 1, 0, k - 2)
    q_lo = np.take_along_axis(qv, idx[:, None], axis=1)[:, 0]
    q_hi = np.take_along_axis(qv, (idx + 1)[:, None], axis=1)[:, 0]
    z_lo, z_hi = z_knots[idx], z_knots[idx + 1]

    # Segments narrower than the measurement resolution are widened to it. The data cannot
    # resolve a difference smaller than the recorded precision, so a narrower segment carries no
    # real information about position within it, and dividing by its width manufactures one.
    width = np.maximum(q_hi - q_lo, MIN_SEGMENT_CM)
    out[valid] = z_lo + (yv - q_lo) * (z_hi - z_lo) / width
    return out


@dataclass
class WHOReference:
    """WHO 2006 Child Growth Standards — age and sex only, not fitted to any data."""

    name: str = "WHO"

    def fit(self, df: pd.DataFrame) -> WHOReference:  # noqa: D102 - nothing is fitted
        return self

    def predict_quantiles(self, df: pd.DataFrame, taus: np.ndarray = TAU_GRID) -> np.ndarray:
        """Height at each tau from the WHO length/height-for-age LMS table.

        ``y_tau = M * (1 + L*S*z_tau)^(1/L)`` — the inverse of the z-score formula in
        :mod:`growthref.who_lms`. The table has ``L = 1`` throughout, so this is exact.
        """
        table = who_lms._lenanthro()
        sex = pd.to_numeric(df["child_sex"], errors="coerce").to_numpy()
        age = who_lms.round_up(pd.to_numeric(df["child_age_days"], errors="coerce").to_numpy())
        n = len(df)
        l = np.full(n, np.nan); m = np.full(n, np.nan); s = np.full(n, np.nan)
        ok = np.isin(sex, (1, 2)) & ~np.isnan(age) & (age >= 0) & (age <= table.max_age)
        if ok.any():
            si = sex[ok].astype(int) - 1
            ai = age[ok].astype(int)
            l[ok], m[ok], s[ok] = table.l[si, ai], table.m[si, ai], table.s[si, ai]
        z = norm.ppf(np.asarray(taus, dtype=float))
        with np.errstate(invalid="ignore"):
            return m[:, None] * (1.0 + l[:, None] * s[:, None] * z[None, :]) ** (1.0 / l[:, None])


@dataclass
class QuantileGBM:
    """Gradient-boosted quantile regression: one model per tau, then rearrangement.

    Shared by :class:`PooledReference` and :class:`ConditionalReference` so that the only
    difference between them is the covariate list.
    """

    covariates: list[str]
    seed: int
    name: str = "GBM"
    # Chosen on TRAINING data only, trading pinball loss against age-monotonicity: a smoother
    # fit costs ~1.4% pinball and roughly halves the worst age-monotonicity violation. No MICS
    # data of any kind informed this choice (DEVIATIONS D18).
    n_estimators: int = 300
    num_leaves: int = 31
    learning_rate: float = 0.05
    min_child_samples: int = 500
    #: Fit the deviation from the WHO median rather than raw height. Implemented and TESTED, and
    #: left OFF: it was expected to improve age-monotonicity by letting a strictly increasing
    #: standard carry the age trend, but it makes it markedly worse (62% of age steps vs 3.2%),
    #: because the residual carries the well-known decline of HAZ with age and therefore fights
    #: the standard's rise. Kept as an option so the finding is reproducible (DEVIATIONS D18).
    who_offset: bool = False
    taus: np.ndarray = field(default_factory=lambda: TAU_GRID)
    _models: dict[float, Any] = field(default_factory=dict, init=False)
    _categories: dict[str, pd.Index] = field(default_factory=dict, init=False)

    def _baseline(self, df: pd.DataFrame) -> np.ndarray:
        """WHO median height for each row, or zeros when the offset is disabled."""
        if not self.who_offset:
            return np.zeros(len(df))
        return WHOReference().predict_quantiles(df, taus=np.array([0.5]))[:, 0]

    def _design(self, df: pd.DataFrame, *, fitting: bool) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        for column in self.covariates:
            values = df[column]
            if column in CATEGORICAL:
                if fitting:
                    self._categories[column] = pd.Index(sorted(values.dropna().unique()))
                codes = pd.Categorical(values, categories=self._categories[column]).codes
                # -1 marks "absent or unseen at training time" and is a real level to the tree,
                # never silently merged with a seen category.
                X[column] = codes.astype(float)
            else:
                X[column] = pd.to_numeric(values, errors="coerce")
        return X

    def fit(self, df: pd.DataFrame, y_col: str = "child_height_cm") -> QuantileGBM:
        import lightgbm as lgb

        X = self._design(df, fitting=True)
        y = pd.to_numeric(df[y_col], errors="coerce").to_numpy() - self._baseline(df)
        keep = ~np.isnan(y)
        X, y = X.loc[keep], y[keep]
        for tau in self.taus:
            model = lgb.LGBMRegressor(
                objective="quantile", alpha=float(tau),
                n_estimators=self.n_estimators, num_leaves=self.num_leaves,
                learning_rate=self.learning_rate, min_child_samples=self.min_child_samples,
                random_state=self.seed, verbose=-1, n_jobs=-1,
            )
            model.fit(X, y)
            self._models[float(tau)] = model
        return self

    def predict_quantiles(self, df: pd.DataFrame, taus: np.ndarray | None = None) -> np.ndarray:
        if taus is None:
            taus = self.taus
        X = self._design(df, fitting=False)
        preds = np.column_stack([self._models[float(t)].predict(X) for t in taus])
        return rearrange(preds + self._baseline(df)[:, None])

    def age_monotonicity(self, df: pd.DataFrame, n_profiles: int = 200) -> dict[str, float]:
        """Fraction of age steps at which a predicted quantile falls as age rises.

        A growth reference whose expected height decreases with age is not a growth reference.
        The pre-registered plan enforced this with a LightGBM monotone constraint, but LightGBM
        **cannot combine monotone constraints with the quantile objective** ("Cannot use
        monotone_constraints in quantile objective"), so the constraint is unavailable rather
        than declined (DEVIATIONS D18). Instead the property is measured: real covariate profiles
        are swept across the full age range and every predicted quantile is checked for descent.

        Reported, never silently assumed to hold.
        """
        if "child_age_months" not in self.covariates:
            return {"checked": 0.0, "violation_rate": float("nan"), "max_drop_cm": float("nan")}
        rng = np.random.default_rng(self.seed)
        pool = df.dropna(subset=[c for c in self.covariates if c != "child_age_months"])
        if pool.empty:
            return {"checked": 0.0, "violation_rate": float("nan"), "max_drop_cm": float("nan")}
        take = pool.iloc[rng.choice(len(pool), size=min(n_profiles, len(pool)), replace=False)]
        ages = np.arange(0, 60, 1.0)
        grid = take.loc[take.index.repeat(len(ages))].copy()
        grid["child_age_months"] = np.tile(ages, len(take))
        q = self.predict_quantiles(grid)
        q = q.reshape(len(take), len(ages), -1)
        diffs = np.diff(q, axis=1)
        return {
            "checked": float(diffs.size),
            "violation_rate": float((diffs < -1e-9).mean()),
            "max_drop_cm": float(-diffs.min()) if diffs.size else float("nan"),
        }


def pooled_reference(seed: int) -> QuantileGBM:
    """Age and sex only, fitted to the training data (the 'actual population' reference)."""
    return QuantileGBM(covariates=["child_age_months", "child_sex"], seed=seed, name="POOLED")


def conditional_reference(covariates: list[str], seed: int, name: str) -> QuantileGBM:
    """Age, sex and the approved conditioning set."""
    return QuantileGBM(covariates=list(covariates), seed=seed, name=name)
