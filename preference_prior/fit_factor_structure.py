from __future__ import annotations

import json
import numpy as np
from scipy.optimize import minimize

from factor_analysis import EFA


N_FACTORS = 28
PROMAX_POWER = 4

# Presentation labels and orientations. Reversing a factor changes its loadings
# and its correlations with other factors, but not the fitted covariance.
FACTOR_TITLES = {
    1: "Art-House vs. Schlock",
    2: "Classic Hollywood",
    3: "International Cinema",
    4: "Emotional Catharsis",
    5: "Russian & European Cinema",
    6: "Fantastical Adventure",
    7: "Gritty Crime & Conflict",
    8: "Spy & Heist Thrillers",
    9: "Documentaries & Social Commentary",
    10: "Teen Romance & Comedy",
    11: "1980s Pop Nostalgia",
    12: "Horror",
    13: "Adventure & Disaster Spectacle",
    14: "Family Films vs. Adult Relationships",
    15: "Experimental Art Cinema",
    16: "Japanese Cinema",
    17: "Acclaimed Cinema vs. Schlock",
    18: "Cinephile Favorites",
    19: "Unidentified",
    20: "Historical Action Epics",
    21: "Women & Queer Narratives",
    22: "Straight-Faced Suspense",
    23: "Engaging vs. Tedious Cinema",
    24: "Campy Creature Features",
    25: "Television & Animation vs. Road & Frontier Cinema",
    26: "Psychological & Crime Thrillers",
    27: "Broad & Bawdy Comedy",
    28: "Action Thrillers",
}
REVERSED_FACTORS = {1, 15, 18, 19, 21}


def presentation_signs() -> np.ndarray:
    return np.array([
        -1 if number in REVERSED_FACTORS else 1
        for number in range(1, N_FACTORS + 1)
    ], dtype=int)


def apply_presentation_signs(result: dict) -> dict:
    """Orient a saved or freshly fitted model without changing its covariance."""
    current = np.asarray(result.get("presentation_signs", [1] * N_FACTORS), dtype=int)
    target = presentation_signs()
    if current.shape != target.shape or not np.all(np.isin(current, (-1, 1))):
        raise ValueError("Invalid saved preference-factor orientation")
    change = current * target
    for key in (
        "pattern_loadings_standardized",
        "pattern_loadings_coefficient_units",
        "structure_loadings_standardized",
    ):
        values = np.asarray(result[key], dtype=float)
        result[key] = (values * change[None, :]).tolist()
    phi = np.asarray(result["factor_correlation"], dtype=float)
    result["factor_correlation"] = (phi * np.outer(change, change)).tolist()
    result["presentation_signs"] = target.tolist()
    return result


def fit_ml(correlation: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Profile ML factor analysis over diagonal uniquenesses.

    For a fixed diagonal Psi, the optimal loadings come from the leading
    eigenpairs of Psi^(-1/2) R Psi^(-1/2). This leaves only p log-uniquenesses
    for L-BFGS-B to optimize, rather than p*k rotation-indeterminate loadings.
    """
    p = len(correlation)
    logdet_observed = np.linalg.slogdet(correlation)[1]

    def profile(log_psi: np.ndarray, *, include_loadings: bool = False):
        psi = np.exp(log_psi)
        root = np.sqrt(psi)
        standardized = correlation / np.outer(root, root)
        values, vectors = np.linalg.eigh(standardized)
        values, vectors = values[::-1], vectors[:, ::-1]
        selected = np.maximum(values[:N_FACTORS], 1.0)
        model_values = np.ones(p)
        model_values[:N_FACTORS] = selected
        objective = (
            log_psi.sum() + np.log(model_values).sum()
            + np.sum(values / model_values) - logdet_observed - p
        )
        # Envelope-theorem derivative with respect to log(Psi); selected
        # factor directions contribute zero at their conditional optimum.
        gradient = (vectors**2) @ (
            1 / model_values - values / model_values**2
        )
        if include_loadings:
            loadings = root[:, None] * vectors[:, :N_FACTORS] * np.sqrt(
                np.maximum(values[:N_FACTORS] - 1.0, 0.0)
            )
            return loadings, psi, float(objective)
        return float(objective), gradient

    attempts = []
    bounds = [(np.log(1e-7), np.log(1.0))] * p
    for start in (0.2, 0.5, 0.8):
        fitted = minimize(
            profile, np.full(p, np.log(start)), method="L-BFGS-B",
            jac=True, bounds=bounds,
            options={"maxiter": 2500, "ftol": 1e-12, "gtol": 1e-8},
        )
        attempts.append(fitted)
        print(f"ML start {start}: discrepancy={fitted.fun:.8f}, "
              f"iterations={fitted.nit}, success={fitted.success}", flush=True)
    best = min(attempts, key=lambda result: result.fun)
    loadings, uniqueness, discrepancy = profile(best.x, include_loadings=True)
    if not best.success:
        raise RuntimeError(f"ML optimizer failed: {best.message}")
    if np.any(np.isclose(uniqueness, np.exp(bounds[0][0]))) or np.any(
        np.isclose(uniqueness, 1.0)
    ):
        raise RuntimeError("An ML uniqueness reached its optimization boundary")
    return loadings, uniqueness, {
        "discrepancy": discrepancy,
        "iterations": int(best.nit),
        "optimizer_message": str(best.message),
        "starting_discrepancies": [float(result.fun) for result in attempts],
        "max_start_discrepancy_difference": float(
            max(result.fun for result in attempts) - min(result.fun for result in attempts)
        ),
    }


def fit_and_rotate(prior_file) -> dict:
    prior = json.loads(prior_file.read_text(encoding="utf-8"))
    covariance = np.asarray(prior["covariance"], dtype=float)
    coefficient_sd = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(coefficient_sd, coefficient_sd)
    names = prior["factor_names"]
    if covariance.shape != (115, 115) or not np.allclose(correlation, prior["correlation"]):
        raise ValueError("The saved preference covariance/correlation is inconsistent")

    unrotated, uniqueness_std, diagnostics = fit_ml(correlation)
    rotator = EFA(n_components=N_FACTORS, rotation="promax")
    pattern_std, factor_correlation = rotator.oblique_rotation(
        unrotated, method="promax", power=PROMAX_POWER,
    )
    if not np.allclose(np.diag(factor_correlation), 1.0, atol=1e-7):
        raise ValueError("Promax factors were not normalized to unit variance")
    if np.linalg.eigvalsh(factor_correlation)[0] <= 0:
        raise ValueError("Promax factor correlation matrix is not positive definite")

    # Put the strongest pattern columns first and orient each by its largest
    # absolute standardized loading. This does not assign independent variance
    # shares to oblique factors.
    order = np.argsort(np.sum(pattern_std**2, axis=0))[::-1]
    pattern_std = pattern_std[:, order]
    factor_correlation = factor_correlation[np.ix_(order, order)]
    strongest = np.argmax(np.abs(pattern_std), axis=0)
    signs = np.sign(pattern_std[strongest, np.arange(N_FACTORS)])
    pattern_std *= signs[None, :]
    factor_correlation *= np.outer(signs, signs)

    modeled = pattern_std @ factor_correlation @ pattern_std.T + np.diag(uniqueness_std)
    unrotated_modeled = unrotated @ unrotated.T + np.diag(uniqueness_std)
    rotation_error = float(np.max(np.abs(modeled - unrotated_modeled)))
    if rotation_error > 1e-7:
        raise ValueError(f"Promax changed the model-implied covariance: {rotation_error}")
    residual = correlation - modeled
    offdiag = residual[np.triu_indices(len(correlation), 1)]
    pattern_raw = coefficient_sd[:, None] * pattern_std
    uniqueness_raw = coefficient_sd**2 * uniqueness_std
    modeled_covariance = coefficient_sd[:, None] * modeled * coefficient_sd[None, :]
    factor_structure = pattern_std @ factor_correlation
    diagnostics.update({
        "srmr_off_diagonal": float(np.sqrt(np.mean(offdiag**2))),
        "max_absolute_off_diagonal_residual": float(np.max(np.abs(offdiag))),
        "max_absolute_diagonal_residual": float(np.max(np.abs(np.diag(residual)))),
        "minimum_uniqueness_std": float(uniqueness_std.min()),
        "maximum_uniqueness_std": float(uniqueness_std.max()),
        "minimum_factor_correlation_eigenvalue": float(
            np.linalg.eigvalsh(factor_correlation)[0]
        ),
        "max_absolute_factor_correlation": float(np.max(np.abs(
            factor_correlation - np.eye(N_FACTORS)
        ))),
        "rotation_reconstruction_error": rotation_error,
        "common_variance_fraction_covariance_scale": float(
            np.trace(pattern_raw @ factor_correlation @ pattern_raw.T)
            / np.trace(covariance)
        ),
        "max_absolute_covariance_residual": float(
            np.max(np.abs(covariance - modeled_covariance))
        ),
    })
    return apply_presentation_signs({
        "source": "preference_prior/population-prior.json",
        "source_users": prior["users"],
        "source_ratings": prior["ratings"],
        "extraction": "Maximum-likelihood factor analysis of the full coefficient covariance",
        "rotation": f"Promax (power {PROMAX_POWER}) of standardized loadings",
        "number_of_factors": N_FACTORS,
        "coefficient_names": names,
        "coefficient_standard_deviations": coefficient_sd.tolist(),
        "pattern_loadings_standardized": pattern_std.tolist(),
        "pattern_loadings_coefficient_units": pattern_raw.tolist(),
        "structure_loadings_standardized": factor_structure.tolist(),
        "factor_correlation": factor_correlation.tolist(),
        "uniquenesses_standardized": uniqueness_std.tolist(),
        "uniquenesses_coefficient_units_squared": uniqueness_raw.tolist(),
        "modeled_covariance": modeled_covariance.tolist(),
        "diagnostics": diagnostics,
    })
