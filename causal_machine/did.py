"""
Difference-in-Differences (DiD) estimator.

Classic 2x2 DiD and two-way fixed effects (TWFE) for panel data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.regression.linear_model import RegressionResultsWrapper


@dataclass
class DiDResult:
    """Results from a Difference-in-Differences estimation."""

    att: float                        # Average Treatment Effect on the Treated
    std_err: float
    conf_int: tuple[float, float]     # 95% confidence interval
    p_value: float
    n_obs: int
    _sm_result: RegressionResultsWrapper

    def summary(self) -> str:
        lo, hi = self.conf_int
        lines = [
            "Difference-in-Differences Results",
            "=" * 38,
            f"  ATT:        {self.att:>10.4f}",
            f"  Std. Err.:  {self.std_err:>10.4f}",
            f"  95% CI:     [{lo:.4f}, {hi:.4f}]",
            f"  p-value:    {self.p_value:>10.4f}",
            f"  N obs:      {self.n_obs:>10d}",
        ]
        return "\n".join(lines)


class DifferenceInDifferences:
    """
    Difference-in-Differences estimator with optional TWFE.

    Parameters
    ----------
    outcome : str
        Column name for the outcome variable.
    treatment : str
        Column name for the binary treatment indicator (1 = treated group).
    time : str
        Column name for the binary post-period indicator (1 = post-treatment).
    unit : str, optional
        Column name for unit identifiers. When provided together with
        `period`, unit and time fixed effects are added (TWFE).
    period : str, optional
        Column name for the time/period variable. Required for TWFE.
    covariates : list[str], optional
        Additional control variables to include in the regression.
    """

    def __init__(
        self,
        outcome: str,
        treatment: str,
        time: str,
        unit: Optional[str] = None,
        period: Optional[str] = None,
        covariates: Optional[list[str]] = None,
    ) -> None:
        self.outcome = outcome
        self.treatment = treatment
        self.time = time
        self.unit = unit
        self.period = period
        self.covariates = covariates or []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, data: pd.DataFrame) -> DiDResult:
        """Fit the DiD model on a pandas DataFrame.

        Parameters
        ----------
        data : pd.DataFrame
            Panel data in long format. Must contain the columns specified
            during initialisation.

        Returns
        -------
        DiDResult
        """
        df = data.copy()
        self._validate(df)
        df = self._add_interaction(df)
        formula = self._build_formula(df)
        fit = smf.ols(formula, data=df).fit(cov_type="HC3")
        return self._extract_result(fit)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate(self, df: pd.DataFrame) -> None:
        required = [self.outcome, self.treatment, self.time] + self.covariates
        if self.unit:
            required.append(self.unit)
        if self.period:
            required.append(self.period)
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in data: {missing}")

        for col in [self.treatment, self.time]:
            unique = set(df[col].dropna().unique())
            if not unique.issubset({0, 1}):
                raise ValueError(
                    f"Column '{col}' must be binary (0/1). Found: {unique}"
                )

    def _add_interaction(self, df: pd.DataFrame) -> pd.DataFrame:
        df["_did_interaction"] = df[self.treatment] * df[self.time]
        return df

    def _build_formula(self, df: pd.DataFrame) -> str:
        rhs_terms = [self.treatment, self.time, "_did_interaction"]

        if self.covariates:
            rhs_terms += self.covariates

        # Unit and time fixed effects (TWFE)
        if self.unit and self.period:
            df[self.unit] = df[self.unit].astype("category")
            df[self.period] = df[self.period].astype("category")
            rhs_terms += [f"C({self.unit})", f"C({self.period})"]
        elif self.unit:
            df[self.unit] = df[self.unit].astype("category")
            rhs_terms.append(f"C({self.unit})")

        formula = f"{self.outcome} ~ {' + '.join(rhs_terms)}"
        return formula

    def _extract_result(self, fit: RegressionResultsWrapper) -> DiDResult:
        att = fit.params["_did_interaction"]
        se = fit.bse["_did_interaction"]
        ci = tuple(fit.conf_int().loc["_did_interaction"].tolist())
        pval = fit.pvalues["_did_interaction"]
        return DiDResult(
            att=att,
            std_err=se,
            conf_int=ci,
            p_value=pval,
            n_obs=int(fit.nobs),
            _sm_result=fit,
        )
