"""Module 3a - Error-adjusted crop area with a confidence interval.

Implements the stratified estimator of Olofsson et al. (2013, 2014,
"Good practices for estimating area and assessing accuracy of land change",
RSE 148:42-57), which is the method the proposal cites (refs [10], [11]) and
the one used for national crop-area statistics (e.g. Wagner et al. 2026, Ukraine).

Why not just add up the classified fields ("pixel counting")?
Pixel counting is biased whenever omission and commission errors do not cancel.
The stratified estimator uses a probability reference sample (VGreen field
checks) to correct that bias and gives a standard error, hence a 95 % CI.

Notation (map classes = strata i, reference classes j):
    W_i      = mapped area proportion of stratum i
    n_ij     = sample units mapped i and found j on the ground
    p_ij     = W_i * n_ij / n_i.                         (eq. 4)
    p_.j     = sum_i p_ij                                 estimated area proportion
    SE(p_.j) = sqrt( sum_i W_i^2 (n_ij/n_i.)(1-n_ij/n_i.) / (n_i.-1) )   (eq. 10)
    A_j      = A_total * p_.j,  CI95 = A_j +- 1.96 * A_total * SE(p_.j)
    U_i = p_ii/p_i. (user's acc.), P_j = p_jj/p_.j (producer's), O = sum p_jj
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import units

Z95 = 1.959964


@dataclass
class AreaEstimate:
    classes: list
    mapped_area_m2: pd.Series
    adjusted_area_m2: pd.Series
    se_area_m2: pd.Series
    ci95_low_m2: pd.Series
    ci95_high_m2: pd.Series
    users_accuracy: pd.Series
    users_se: pd.Series
    producers_accuracy: pd.Series
    producers_se: pd.Series
    overall_accuracy: float
    overall_se: float
    error_matrix_counts: pd.DataFrame
    error_matrix_proportions: pd.DataFrame

    def summary(self, unit: str = "acres") -> pd.DataFrame:
        conv = units.m2_to_acres if unit == "acres" else units.m2_to_hectares
        df = pd.DataFrame({
            f"mapped_{unit}": conv(self.mapped_area_m2),
            f"adjusted_{unit}": conv(self.adjusted_area_m2),
            f"se_{unit}": conv(self.se_area_m2),
            f"ci95_low_{unit}": conv(self.ci95_low_m2),
            f"ci95_high_{unit}": conv(self.ci95_high_m2),
            "users_accuracy": self.users_accuracy,
            "users_se": self.users_se,
            "producers_accuracy": self.producers_accuracy,
            "producers_se": self.producers_se,
        })
        df.index.name = "class"
        return df


def stratified_area_estimate(map_class: np.ndarray, ref_class: np.ndarray,
                             stratum_area_m2: dict, classes: list | None = None) -> AreaEstimate:
    """map_class/ref_class: per sample unit. stratum_area_m2: mapped area of every map class
    (strata must cover the whole AOI, including a 'non-field / other' stratum)."""
    map_class = np.asarray(map_class)
    ref_class = np.asarray(ref_class)
    strata = list(stratum_area_m2)
    classes = classes or sorted(set(strata) | set(np.unique(ref_class)), key=str)
    A_tot = float(sum(stratum_area_m2.values()))
    W = pd.Series({s: stratum_area_m2[s] / A_tot for s in strata})

    n = pd.crosstab(pd.Series(map_class, name="map"), pd.Series(ref_class, name="reference"))
    n = n.reindex(index=strata, columns=classes, fill_value=0)
    n_i = n.sum(axis=1)
    if (n_i < 2).any():
        missing = list(n_i[n_i < 2].index)
        raise ValueError(f"Every stratum needs >= 2 reference samples; too few in {missing}")
    frac = n.div(n_i, axis=0)
    p = frac.mul(W, axis=0)  # p_ij
    p_j = p.sum(axis=0)
    p_i = p.sum(axis=1)

    var_pj = (frac * (1 - frac)).div(n_i - 1, axis=0).mul(W ** 2, axis=0).sum(axis=0)
    se_pj = np.sqrt(var_pj)

    diag = pd.Series({c: p.loc[c, c] if c in p.index else 0.0 for c in classes})
    U = pd.Series({c: (diag[c] / p_i[c]) if c in p_i and p_i[c] > 0 else np.nan for c in classes})
    P = pd.Series({c: (diag[c] / p_j[c]) if p_j[c] > 0 else np.nan for c in classes})
    O = float(diag.sum())

    U_se = pd.Series({c: np.sqrt(U[c] * (1 - U[c]) / (n_i[c] - 1)) if c in n_i else np.nan for c in classes})
    O_se = float(np.sqrt(sum(W[i] ** 2 * U.get(i, 0) * (1 - U.get(i, 0)) / (n_i[i] - 1)
                             for i in strata if i in U and np.isfinite(U[i]))))
    # producer's accuracy variance, Olofsson et al. 2014 eq. 7 (area-weighted counts N_i. = A_i)
    N_i = pd.Series(stratum_area_m2)
    P_se = {}
    for j in classes:
        Nj_hat = float(sum(N_i[i] / n_i[i] * n.loc[i, j] for i in strata))
        if Nj_hat <= 0 or not np.isfinite(P[j]):
            P_se[j] = np.nan
            continue
        term1 = 0.0
        if j in strata and n_i[j] > 1:
            term1 = N_i[j] ** 2 * (1 - P[j]) ** 2 * U[j] * (1 - U[j]) / (n_i[j] - 1)
        term2 = sum(N_i[i] ** 2 * frac.loc[i, j] * (1 - frac.loc[i, j]) / (n_i[i] - 1)
                    for i in strata if i != j)
        P_se[j] = float(np.sqrt((term1 + P[j] ** 2 * term2) / Nj_hat ** 2))

    adjusted = p_j * A_tot
    se_a = se_pj * A_tot
    mapped = pd.Series({c: stratum_area_m2.get(c, 0.0) for c in classes})
    return AreaEstimate(
        classes=classes, mapped_area_m2=mapped, adjusted_area_m2=adjusted, se_area_m2=se_a,
        ci95_low_m2=(adjusted - Z95 * se_a).clip(lower=0), ci95_high_m2=adjusted + Z95 * se_a,
        users_accuracy=U, users_se=U_se, producers_accuracy=P, producers_se=pd.Series(P_se),
        overall_accuracy=O, overall_se=O_se, error_matrix_counts=n, error_matrix_proportions=p,
    )
