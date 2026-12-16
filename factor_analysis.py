from __future__ import annotations

import math
import warnings
from typing import Any, Literal, Sequence, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


np.set_printoptions(suppress=True, precision=4)
np.set_printoptions(linewidth=200)

class UnderidentifiedModelError(Exception):
    """Exception raised when the model is under-identified."""
    def __init__(
        self,
        message: str = "The model is under-identified: its free parameters cannot be uniquely estimated.",
    ) -> None:
        self.message = message
        super().__init__(self.message)

class InvalidFactorScoreMethodError(Exception):
    """Custom exception raised when an unsupported factor score computation method is provided."""
    def __init__(self, method: str) -> None:
        self.method = method
        super().__init__(f"The factor score computation method '{method}' is not supported. Please choose from 'Bartlett', 'Thurstone', or 'Harman'.")

class EFA:
    """
    Class for performing Factor Analysis on datasets.

    This class implements factor analysis, a method used in statistics to model observed variables
    and their underlying latent factors. It is particularly useful in the fields of social science,
    finance, and other areas where data reduction is necessary.

    Attributes
    ----------
    n_components : int, optional
        The number of factors to extract. If None, parallel analysis selects
        the count from raw data or from a correlation matrix with a supplied
        sample size.
    parallel_analysis_n_iter : int, optional
        Number of simulated datasets used for automatic parallel analysis.
        Defaults to 500.
    parallel_analysis_percentile : float, optional
        Simulated-eigenvalue percentile used for automatic parallel analysis.
        Pass None to use the mean instead. Defaults to 95.0.
    parallel_analysis_method : {"pca", "paf", "smc"}, optional
        Eigenvalues used for automatic parallel analysis. PAF uses iterated
        one-factor communalities; SMC uses squared multiple correlations on
        the reduced-matrix diagonal. Defaults to "pca".
    parallel_analysis_random_state : int or None, optional
        Random seed for automatic parallel analysis. Defaults to 0 for
        reproducible component selection; pass None for nondeterministic runs.
    max_iter : int
        The maximum number of iterations for orthogonal rotation.
    rotation : str
        The method used for rotation. If None, no rotation is performed.

    Methods
    -------
    ortho_rotation()
        Performs orthogonal rotation on the factors.
    fit_from_correlation_matrix(correlation_matrix)
        Fits the model from a provided correlation matrix.
    fit_from_data(data)
        Fits the model using raw data.
    transform(data)
        Transforms the data according to the fitted model.
    print_factor()
        Prints the factor analysis results.
    variable_factors()
        Returns variable factor loadings.

    References
    -------------
    - RStudio Tutorial on Factor Analysis:
      https://rstudio-pubs-static.s3.amazonaws.com/248633_285bf24ae8c34d87a0da6f850636eb59.html
    - Scikit-Learn's Implementation of Factor Analysis:
      https://github.com/scikit-learn/scikit-learn/blob/364c77e04/sklearn/decomposition/_factor_analysis.py#L37
    - Discussion on Factor Rotation Methods:
      https://stats.stackexchange.com/questions/185216/factor-rotation-methods-varimax-quartimax-oblimin-etc-what-do-the-names-mean
    - Factor Analysis - University of Minnesota
      http://users.stat.umn.edu/~helwig/notes/factanal-Notes.pdf
    """

    def __init__(
        self,
        n_components: int | None = None,
        max_iter: int = 100,
        rotation: str | None = "varimax",
        parallel_analysis_n_iter: int = 500,
        parallel_analysis_percentile: float | None = 95.0,
        parallel_analysis_random_state: int | None = 0,
        parallel_analysis_method: Literal["pca", "paf", "smc"] = "pca",
    ):
        """
        Initializes the EFA instance.

        Parameters
        ----------
        n_components : int, optional
            Number of factors to extract. If None, parallel analysis selects the
            number of factors from the observed data. Defaults to None.
        max_iter : int, optional
            Maximum number of iterations for orthogonal rotation. Defaults to 100.
        rotation : str, optional
            Rotation method. Supported options are ``None``, ``"varimax"``,
            ``"quartimax"``, ``"equamax"``, ``"promax"``, and ``"oblimin"``.
            Defaults to ``"varimax"``.
        parallel_analysis_n_iter : int, optional
            Number of random simulations used when ``n_components`` is None.
            Defaults to 500.
        parallel_analysis_percentile : float, optional
            Percentile used when ``n_components`` is None. Pass None for the
            simulated mean. Defaults to 95.0.
        parallel_analysis_random_state : int or None, optional
            Seed used when ``n_components`` is None. Defaults to 0.
        parallel_analysis_method : {"pca", "paf", "smc"}, optional
            Eigenvalue method used when ``n_components`` is None. Defaults to
            "pca". This selects the count; it does not change EFA extraction.
        """
        if n_components is not None and (
            isinstance(n_components, bool)
            or not isinstance(n_components, (int, np.integer))
            or n_components < 1
        ):
            raise ValueError("`n_components` must be a positive integer or None.")
        if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 0:
            raise ValueError("`max_iter` must be a nonnegative integer.")
        if isinstance(parallel_analysis_n_iter, bool) or not isinstance(
            parallel_analysis_n_iter, (int, np.integer)
        ) or parallel_analysis_n_iter < 1:
            raise ValueError("`parallel_analysis_n_iter` must be a positive integer.")
        if parallel_analysis_percentile is not None and (
            isinstance(parallel_analysis_percentile, bool)
            or not isinstance(parallel_analysis_percentile, (int, float, np.integer, np.floating))
            or not np.isfinite(parallel_analysis_percentile)
            or not 0 <= parallel_analysis_percentile <= 100
        ):
            raise ValueError("`parallel_analysis_percentile` must be between 0 and 100 or None.")
        if not isinstance(parallel_analysis_method, str) or parallel_analysis_method.lower() not in ("pca", "paf", "smc"):
            raise ValueError("`parallel_analysis_method` must be 'pca', 'paf', or 'smc'.")

        self.n_components = n_components
        self.max_iter = max_iter
        self.rotation = rotation
        self.parallel_analysis_n_iter = parallel_analysis_n_iter
        self.parallel_analysis_percentile = parallel_analysis_percentile
        self.parallel_analysis_random_state = parallel_analysis_random_state
        self.parallel_analysis_method = parallel_analysis_method.lower()

    @staticmethod
    def _validate_correlation_matrix(correlation_matrix: np.ndarray) -> None:
        """Validate the assumptions required to fit EFA from correlations.

        The spectral extraction requires a positive semidefinite correlation
        matrix. Singular matrices are allowed, which is important when there
        are at least as many variables as observations.
        """

        if not isinstance(correlation_matrix, np.ndarray):
            raise TypeError("`correlation_matrix` must be a NumPy array.")
        if correlation_matrix.ndim != 2:
            raise ValueError("`correlation_matrix` must be a two-dimensional array.")
        if correlation_matrix.shape[0] != correlation_matrix.shape[1]:
            raise ValueError("`correlation_matrix` must be square.")
        if correlation_matrix.shape[0] < 2:
            raise ValueError("`correlation_matrix` must contain at least two variables.")
        if not np.issubdtype(correlation_matrix.dtype, np.number):
            raise TypeError("`correlation_matrix` must contain numeric values.")
        if np.iscomplexobj(correlation_matrix) or not np.all(np.isfinite(correlation_matrix)):
            raise ValueError("`correlation_matrix` must contain finite real values.")
        if not np.allclose(correlation_matrix, correlation_matrix.T, atol=1e-8):
            raise ValueError("`correlation_matrix` must be symmetric.")
        if not np.allclose(np.diag(correlation_matrix), 1.0, atol=1e-8):
            raise ValueError("`correlation_matrix` must have ones on its diagonal.")

        eigenvalues = np.linalg.eigvalsh(correlation_matrix)
        minimum_eigenvalue = np.min(eigenvalues)
        tolerance = np.finfo(float).eps * correlation_matrix.shape[0]
        if minimum_eigenvalue < -tolerance:
            raise ValueError(
                "`correlation_matrix` must be positive semidefinite."
            )

    def ortho_rotation(self, components: np.ndarray, method: str = "varimax", tol: float = 1e-6) -> np.ndarray:
        """
        Perform orthogonal rotation on the factor loadings matrix using Varimax or Quartimax method.

        This method applies an orthogonal rotation to the factor loadings matrix to make the
        loadings more interpretable.
        Varimax aims to maximize the variance of the squared loadings, while Quartimax simplifies factors.

        Parameters
        ----------
        components : numpy.ndarray
            The factor loadings matrix of shape (p, k).
        method : str, optional
            The rotation method to use. Options are 'varimax' or 'quartimax'. Defaults to 'varimax'.
        tol : float, optional
            Tolerance for convergence. Defaults to 1e-6.

        Returns
        -------
        numpy.ndarray
            The rotated factor loadings matrix of shape (p, k).
        """

        if not isinstance(components, np.ndarray) or components.ndim != 2:
            raise ValueError("`components` must be a two-dimensional NumPy array.")
        if not np.all(np.isfinite(components)):
            raise ValueError("`components` must contain only finite values.")
        if components.shape[1] < 1:
            raise ValueError("`components` must contain at least one factor.")
        if not isinstance(self.max_iter, (int, np.integer)) or self.max_iter < 0:
            raise ValueError("`max_iter` must be a nonnegative integer.")
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("`tol` must be positive and finite.")

        # Validate input rotation method.
        if method not in {"varimax", "quartimax", "equamax", "parsimax"}:
            raise ValueError(f"Unknown rotation method: {method}")

        nrow, ncol = components.shape
        gamma_dict = {
            "varimax": 1,
            "quartimax": 0,
            # Equamax depends on the number of factors in the loadings being
            # rotated, which may differ from the optional constructor argument.
            "equamax": ncol / 2,
            "parsimax": nrow * (ncol - 1) / (nrow + ncol - 2),
        }
        gamma = gamma_dict[method]

        rotation_matrix = np.eye(ncol)  # Identity matrix for initial rotation
        var = 0  # Variable to monitor convergence

        for _ in range(self.max_iter):
            # Compute the rotated factor loadings using the current rotation matrix
            comp_rot = components @ rotation_matrix

            # Calculate the temporary matrix for rotation
            tmp = (gamma/nrow) * comp_rot * np.transpose((comp_rot**2).sum(axis=0))

            # Singular Value Decomposition (SVD)
            u, s, v = np.linalg.svd(np.dot(components.T, comp_rot**3 - tmp))
            rotation_matrix = np.dot(u,v)
            var_new = np.sum(s)

            # Check for convergence based on the change in singular values
            if var != 0 and var_new < var * (1 + tol):
                break
            var = var_new

        # Apply final rotation to factor loadings
        return components @ rotation_matrix

    def oblique_rotation(
        self,
        components: np.ndarray,
        method: str = "promax",
        *,
        power: int = 4,
        gamma: float = 0.0,
        tol: float = 1e-6,
        ) -> tuple[np.ndarray, np.ndarray]:
        """
        Perform oblique rotation on the factor loadings matrix.

        This method supports Promax and direct Oblimin rotations. Unlike orthogonal
        rotations, oblique rotations allow factors to be correlated and therefore
        return both the rotated loadings and the factor correlation matrix.

        Parameters
        ----------
        components : numpy.ndarray
            Factor loadings matrix of shape (n_features, n_factors).
        method : {"promax", "oblimin"}, optional
            Oblique rotation method to use. Defaults to ``"promax"``.
        power : int, optional
            Power used for Promax target construction. Common values are 3 or 4.
            Only used when ``method="promax"``. Defaults to 4.
        gamma : float, optional
            Oblimin family parameter. ``gamma=0`` corresponds to the common
            quartimin-style direct oblimin criterion. Only used when
            ``method="oblimin"``. Defaults to 0.0.
        tol : float, optional
            Convergence tolerance. Defaults to 1e-6.

        Returns
        -------
        rotated_components : numpy.ndarray
            Obliquely rotated factor loadings matrix of shape
            (n_features, n_factors).
        factor_correlation : numpy.ndarray
            Factor correlation matrix of shape (n_factors, n_factors).

        Raises
        ------
        TypeError
            If ``components`` is not a NumPy array.
        ValueError
            If inputs are malformed or an unknown oblique rotation method is given.
        """

        if not isinstance(components, np.ndarray):
            raise TypeError("`components` must be a numpy ndarray.")

        if components.ndim != 2:
            raise ValueError("`components` must be a 2-dimensional array.")

        if method not in {"promax", "oblimin"}:
            raise ValueError(f"Unknown oblique rotation method: {method}")

        n_features, n_factors = components.shape

        if n_factors < 2:
            raise ValueError("Oblique rotation requires at least two factors.")

        if method == "promax":
            if power < 2:
                raise ValueError("`power` must be >= 2 for Promax rotation.")

            # Promax starts from an orthogonal Varimax solution.
            orthogonal_loadings = self.ortho_rotation(
                components,
                method="varimax",
                tol=tol,
            )

            # Construct the Promax target. Signs are preserved while larger
            # loadings are emphasized.
            target = (
                np.sign(orthogonal_loadings)
                * np.abs(orthogonal_loadings) ** power
            )

            # Estimate the oblique transformation matrix using least squares.
            transform_matrix = np.linalg.pinv(orthogonal_loadings) @ target

            # Normalize the transformation so the factor correlation matrix has
            # approximately unit diagonal.
            factor_correlation = np.linalg.pinv(
                transform_matrix.T @ transform_matrix
            )
            scale = np.sqrt(np.diag(factor_correlation))
            scale[scale == 0] = 1.0

            transform_matrix = transform_matrix @ np.diag(scale)
            rotated_components = orthogonal_loadings @ transform_matrix

            factor_correlation = np.linalg.pinv(
                transform_matrix.T @ transform_matrix
            )

            self.rotation_converged_ = True
            self.rotation_n_iter_ = 0
            self.rotation_objective_ = None

            return rotated_components, factor_correlation

        def _oblimin_objective(
            loadings: np.ndarray,
        ) -> tuple[float, np.ndarray]:
            """
            Compute the direct oblimin criterion and gradient.

            Parameters
            ----------
            loadings : numpy.ndarray
                Current rotated loadings matrix of shape
                (n_features, n_factors).

            Returns
            -------
            criterion : float
                Current oblimin objective value.
            gradient : numpy.ndarray
                Gradient matrix with the same shape as ``loadings``.
            """

            squared_loadings = loadings**2

            # Center the squared loadings across variables when gamma is nonzero.
            # With gamma=0, this reduces to the standard quartimin criterion.
            if gamma != 0:
                centering_matrix = (
                    np.eye(n_features)
                    - np.ones((n_features, n_features)) * gamma / n_features
                )
                squared_loadings = centering_matrix @ squared_loadings

            off_diagonal = np.ones((n_factors, n_factors)) - np.eye(n_factors)

            gradient = loadings * (squared_loadings @ off_diagonal)
            criterion = np.sum(loadings**2 * (squared_loadings @ off_diagonal)) / 4

            return criterion, gradient

        # Direct oblimin rotation via gradient projection.
        rotation_matrix = np.eye(n_factors)
        step_size = 1.0

        rotated_components = components.copy()
        criterion, gradient = _oblimin_objective(rotated_components)

        # Gradient with respect to the oblique transformation matrix. The
        # inverse-transpose in L = A R^-T changes both the sign and orientation
        # relative to the loading-matrix gradient.
        rotation_gradient = -(components.T @ gradient).T

        converged = False
        iteration = 0
        for iteration in range(1, self.max_iter + 1):
            # Project the gradient so each column of the rotation matrix remains
            # normalized during optimization.
            projected_gradient = rotation_gradient - rotation_matrix @ np.diag(
                np.sum(rotation_matrix * rotation_gradient, axis=0)
            )

            gradient_norm = np.sqrt(np.sum(projected_gradient**2))

            if gradient_norm < tol:
                converged = True
                break

            step_size *= 2.0

            accepted_step = False
            for _ in range(11):
                candidate_rotation = rotation_matrix - step_size * projected_gradient

                # Normalize columns of the candidate rotation matrix.
                column_norms = np.sqrt(np.sum(candidate_rotation**2, axis=0))
                column_norms[column_norms == 0] = 1.0
                candidate_rotation = candidate_rotation / column_norms

                # In oblique rotation, the pattern matrix is obtained through
                # the inverse-transpose of a nonsingular rotation matrix.
                try:
                    inverse_candidate_rotation = np.linalg.inv(candidate_rotation)
                except np.linalg.LinAlgError:
                    step_size /= 2.0
                    continue
                candidate_loadings = components @ inverse_candidate_rotation.T

                candidate_criterion, candidate_gradient = _oblimin_objective(
                    candidate_loadings
                )

                improvement = criterion - candidate_criterion

                if improvement > 0.5 * gradient_norm**2 * step_size:
                    accepted_step = True
                    break

                step_size /= 2.0

            # Retain the last improving solution when backtracking cannot find
            # a step satisfying the line-search condition.
            if not accepted_step:
                break

            rotation_matrix = candidate_rotation
            rotated_components = candidate_loadings
            criterion = candidate_criterion

            rotation_gradient = -(
                candidate_loadings.T
                @ candidate_gradient
                @ inverse_candidate_rotation
            ).T

        self.rotation_converged_ = converged
        self.rotation_n_iter_ = iteration
        self.rotation_objective_ = criterion
        if not converged:
            warnings.warn(
                "Oblimin rotation did not converge; returning the last "
                "improving solution.",
                RuntimeWarning,
                stacklevel=2,
            )

        factor_correlation = rotation_matrix.T @ rotation_matrix

        # Force exact symmetry and a unit diagonal up to numerical precision.
        factor_correlation = (factor_correlation + factor_correlation.T) / 2
        diagonal_scale = np.sqrt(np.diag(factor_correlation))
        diagonal_scale[diagonal_scale == 0] = 1.0
        factor_correlation = factor_correlation / np.outer(
            diagonal_scale,
            diagonal_scale,
        )

        return rotated_components, factor_correlation

    def fit_from_correlation_matrix(
        self,
        correlation_matrix: np.ndarray,
        feature_names: list | None = None,
        *,
        n_samples: int | None = None,
    ) -> None:
        """
        Fit the model using a given correlation matrix.

        This method calculates eigenvalues and eigenvectors of the correlation
        matrix, derives factor loadings, and computes communalities,
        uniquenesses, and complexity statistics.

        Parameters
        ----------
        correlation_matrix : numpy.ndarray
            The input correlation matrix of shape (p, p).
        feature_names : list, optional
            Optional list of names corresponding to the features.
        n_samples : int, optional
            Number of observations used to calculate ``correlation_matrix``.
            Required when ``n_components`` is None so parallel analysis can
            choose the number of factors.

        Returns
        -------
        None
        """

        self._validate_correlation_matrix(correlation_matrix)

        n_features = correlation_matrix.shape[0]
        if self.n_components is not None and self.n_components > n_features:
            raise ValueError(
                "`n_components` cannot exceed the number of variables in the "
                "correlation matrix."
            )
        if feature_names is not None and len(feature_names) != n_features:
            raise ValueError("`feature_names` must contain one name per variable.")

        # Keep an owned floating-point copy so later caller mutations cannot
        # silently change the fitted model.
        correlation_matrix = np.array(correlation_matrix, dtype=float, copy=True)
        self.correlation_matrix = correlation_matrix

        # Calculate eigenvalues and eigenvectors of the correlation matrix
        eigenvalues, eigenvectors = np.linalg.eigh(correlation_matrix)

        # Sort eigenvalues and corresponding eigenvectors in descending order.
        idx = eigenvalues.argsort()[::-1]
        # Validation permits negligible negative eigenvalues from floating-point
        # roundoff in positive-semidefinite matrices; clipping makes the square
        # root below well-defined without changing the intended model.
        eigenvalues = np.clip(eigenvalues[idx], 0.0, None)
        eigenvectors = eigenvectors[:, idx].T

        # Store eigenvalues and eigenvectors
        self.eigenvalues = eigenvalues
        self.eigenvectors = eigenvectors

        # When no count is specified, parallel analysis compares the observed
        # eigenvalues to those from random data of the same shape. Raw data are
        # preferred because they provide n_samples directly; correlation-matrix
        # callers must supply it explicitly.
        if self.n_components is None:
            if n_samples is None:
                raise ValueError(
                    "`n_samples` is required when `n_components` is None so "
                    "parallel analysis can select the factor count."
                )
            n_components = self.parallel_analysis(
                correlation_matrix=correlation_matrix,
                n_samples=n_samples,
                n_iter=self.parallel_analysis_n_iter,
                percentile=self.parallel_analysis_percentile,
                method=self.parallel_analysis_method,
                random_state=self.parallel_analysis_random_state,
                verbose=False,
            )
            if n_components == 0:
                raise ValueError(
                    "Parallel analysis selected zero factors. Specify "
                    "`n_components` explicitly if a factor solution is required."
                )
        else:
            n_components = self.n_components
        self.n_components_ = n_components

        # Scale eigenvectors by the square root of corresponding eigenvalues to derive factors
        factors = eigenvectors[:n_components] * np.sqrt(eigenvalues[:n_components, None])

        # Apply rotation to factors if a rotation method is specified.
        if self.rotation is not None and len(factors) > 1:
            if self.rotation in {"varimax", "quartimax", "equamax", "parsimax"}:
                factors = self.ortho_rotation(factors.T, method=self.rotation).T
                self.factor_correlation_matrix = np.eye(factors.shape[0])
            elif self.rotation in {"promax", "oblimin"}:
                rotated_factors, factor_correlation = self.oblique_rotation(
                    factors.T,
                    method=self.rotation,
                )
                factors = rotated_factors.T
                self.factor_correlation_matrix = factor_correlation
            else:
                raise ValueError(f"Unknown rotation method: {self.rotation}")
        else:
            self.factor_correlation_matrix = np.eye(factors.shape[0])

        # Store the factors and calculate additional metrics. For oblique
        # rotations, communalities must include Phi: the variance explained by
        # an item's correlated factors is lambda_i Phi lambda_i'. Summing
        # squared loadings is correct only when Phi is the identity matrix.
        self.factors = factors
        loadings = self.factors.T
        self.h2 = np.einsum(
            "ij,jk,ik->i", loadings, self.factor_correlation_matrix, loadings
        )
        # The observed variables are standardized, so the residual variance is
        # one minus the common-factor variance explained by the model.
        self.u2 = 1 - self.h2
        self.noise_variance = np.diag(self.u2)
        complexity_denominator = np.sum(self.factors**4, axis=0)
        self.complexity = np.divide(
            np.sum(self.factors**2, axis=0) ** 2,
            complexity_denominator,
            out=np.full(self.factors.shape[1], np.nan),
            where=complexity_denominator > np.finfo(float).eps,
        )
        self.mean_complexity = float(np.nanmean(self.complexity))
        self.feature_names = feature_names

        # Calculate and store cumulative variance explained
        self.cumulative_variance_explained = np.cumsum(eigenvalues) / np.sum(eigenvalues)

    def fit_from_data(self, data: np.ndarray, feature_names: list | None = None) -> None:
        """
        Fit the model using raw data by computing the correlation matrix.

        This method computes the correlation matrix from the given dataset and then uses
        this matrix to fit the factor analysis model by calling `fit_from_correlation_matrix`.

        Parameters
        ----------
        data : numpy.ndarray
            The input data matrix of shape (n_samples, n_features).
        feature_names : list, optional
            Optional list of names corresponding to the features.

        Returns
        -------
        None
        """

        # Validate that raw data can produce a finite correlation matrix.
        if not isinstance(data, np.ndarray):
            raise TypeError("Data must be a numpy ndarray.")
        if data.ndim != 2:
            raise ValueError("Data must be a 2-dimensional array.")
        if data.shape[0] < 2:
            raise ValueError("Data must contain at least two observations.")
        if data.shape[1] < 2:
            raise ValueError("Data must contain at least two variables.")
        if not np.issubdtype(data.dtype, np.number):
            raise TypeError("Data must contain numeric values.")
        if np.iscomplexobj(data) or not np.all(np.isfinite(data)):
            raise ValueError("Data must contain finite real values.")
        if feature_names is not None and len(feature_names) != data.shape[1]:
            raise ValueError("`feature_names` must contain one name per variable.")

        # Standard deviations of zero make correlations and later raw scoring undefined.
        self.mean = np.mean(data, axis=0)
        self.stdev = np.std(data, axis=0)
        if np.any(self.stdev == 0):
            raise ValueError("Data must not contain zero-variance variables.")

        # Compute the correlation matrix from the data
        correlation_matrix = np.corrcoef(data, rowvar=False)

        # Raw data provide the sample size required for automatic parallel analysis.
        self.fit_from_correlation_matrix(
            correlation_matrix,
            feature_names=feature_names,
            n_samples=data.shape[0],
        )

    def _require_fitted(self) -> None:
        """Raise an informative error when fitted EFA attributes are absent."""

        if not hasattr(self, "factors"):
            raise RuntimeError("Fit the EFA model before accessing its results.")

    def _validate_factor_index(self, factor_num: int) -> None:
        """Validate a zero-based factor index against the fitted solution."""

        self._require_fitted()
        if isinstance(factor_num, bool) or not isinstance(factor_num, (int, np.integer)):
            raise TypeError("Factor number must be an integer.")
        if not 0 <= factor_num < self.factors.shape[0]:
            raise IndexError("Factor number out of range.")

    def transform(
        self,
        datapoints: np.ndarray,
        *,
        raw: bool = False,
        method: Literal["regression", "bartlett"] = "regression",
    ) -> np.ndarray:
        """
        Transform the given datapoints using the fitted factor analysis model.

        This method estimates factor scores from standardized observations. It supports
        regression (Thomson) scores and Bartlett scores. The datapoints can optionally
        be standardized using the training data statistics before scoring.

        Parameters
        ----------
        datapoints : numpy.ndarray
            The input data matrix of shape (n_samples, n_features).
        raw : bool, optional
            If True, standardize datapoints using the mean and standard deviation of
            the training data. If False, datapoints are assumed to be standardized.
            Defaults to False.
        method : {"regression", "bartlett"}, optional
            Factor-score method. Regression scores estimate the conditional expected
            factor values and account for factor correlations. Bartlett scores are
            unbiased with respect to measurement error. Defaults to "regression".

        Returns
        -------
        numpy.ndarray
            The transformed data matrix of shape (n_samples, n_components).
        """

        self._require_fitted()

        # Validate input datapoints.
        if not isinstance(datapoints, np.ndarray):
            raise TypeError("Datapoints must be a numpy ndarray.")
        if datapoints.ndim != 2:
            raise ValueError("Datapoints must be a 2-dimensional array.")
        if datapoints.shape[1] != self.factors.shape[1]:
            raise ValueError(
                "Datapoints must have the same number of columns as the fitted model."
            )
        if method not in {"regression", "bartlett"}:
            raise ValueError("`method` must be either 'regression' or 'bartlett'.")
        if np.iscomplexobj(datapoints) or not np.all(np.isfinite(datapoints)):
            raise ValueError("Datapoints must contain finite real values.")

        # Standardize raw observations using the data from which the model was fit.
        if raw:
            if not hasattr(self, "mean") or not hasattr(self, "stdev"):
                raise ValueError(
                    "Raw scoring is available only after fitting from raw data."
                )
            if np.any(self.stdev == 0):
                raise ValueError("Cannot standardize data with a zero-variance feature.")
            datapoints = (datapoints - self.mean) / self.stdev

        # The fitted factors are stored as (n_factors, n_features), while standard
        # factor-score formulae use a loading matrix of shape (n_features, n_factors).
        loadings = self.factors.T
        uniquenesses = self.u2
        if np.any(uniquenesses <= 0):
            raise ValueError("Factor scores require strictly positive uniquenesses.")

        # Psi is diagonal, so multiplying by Psi^-1 is elementwise and avoids
        # constructing or inverting a dense matrix.
        inverse_uniquenesses = 1.0 / uniquenesses

        try:
            if method == "regression":
                # E[f | x] = Phi Lambda' Sigma^-1 x, where
                # Sigma = Lambda Phi Lambda' + Psi is the model-implied covariance.
                factor_correlation = self.factor_correlation_matrix
                implied_covariance = (
                    loadings @ factor_correlation @ loadings.T
                    + np.diag(uniquenesses)
                )
                score_weights = np.linalg.solve(
                    implied_covariance,
                    loadings @ factor_correlation,
                )
                return datapoints @ score_weights

            # Bartlett scores use weights that are unbiased with respect to the
            # measurement error: (Lambda' Psi^-1 Lambda)^-1 Lambda' Psi^-1.
            weighted_loadings = inverse_uniquenesses[:, np.newaxis] * loadings
            score_weights = np.linalg.solve(
                loadings.T @ weighted_loadings,
                weighted_loadings.T,
            )
        except np.linalg.LinAlgError as error:
            raise ValueError(
                "Factor-score weights could not be computed because the fitted "
                "model is singular."
            ) from error

        return datapoints @ score_weights.T

    @staticmethod
    def _paf_reduced_eigenvalues(
        correlation_matrix: np.ndarray,
    ) -> tuple[np.ndarray, bool, int]:
        """Iterate one-factor PAF communalities, then return reduced roots."""
        inverse = np.linalg.pinv(correlation_matrix, hermitian=True)
        inverse_diagonal = np.diag(inverse)
        communalities = np.zeros(len(inverse_diagonal))
        positive = inverse_diagonal > 0
        communalities[positive] = 1 - 1 / inverse_diagonal[positive]
        communalities = np.clip(communalities, 0.0, 0.999)

        converged = False
        for iteration in range(1, 201):
            reduced = correlation_matrix.copy()
            np.fill_diagonal(reduced, communalities)
            values, vectors = np.linalg.eigh(reduced)
            updated = np.clip(
                np.maximum(values[-1], 0.0) * vectors[:, -1] ** 2,
                0.0, 0.999,
            )
            if np.max(np.abs(updated - communalities)) < 1e-7:
                communalities = updated
                converged = True
                break
            communalities = 0.5 * (communalities + updated)

        reduced = correlation_matrix.copy()
        np.fill_diagonal(reduced, communalities)
        return np.linalg.eigvalsh(reduced)[::-1], converged, iteration

    @staticmethod
    def _smc_reduced_eigenvalues(correlation_matrix: np.ndarray) -> np.ndarray:
        """Use squared multiple correlations on the reduced-matrix diagonal."""
        try:
            factor = cho_factor(correlation_matrix, lower=True, check_finite=False)
            inverse = cho_solve(factor, np.eye(len(correlation_matrix)), check_finite=False)
        except np.linalg.LinAlgError as error:
            raise ValueError("SMC parallel analysis requires a positive-definite correlation matrix.") from error
        communalities = 1.0 - 1.0 / np.diag(inverse)
        if np.any(communalities < -1e-8) or np.any(communalities > 1 + 1e-8):
            raise ValueError("Invalid squared multiple correlations.")
        reduced = correlation_matrix.copy()
        np.fill_diagonal(reduced, np.clip(communalities, 0.0, 1.0))
        return np.linalg.eigvalsh(reduced)[::-1]

    @staticmethod
    def _consecutive_above(observed: np.ndarray, reference: np.ndarray) -> int:
        """Stop retaining roots at the first rank-matched null crossing."""
        above = observed > reference
        return int(np.argmax(~above)) if not np.all(above) else len(above)

    def parallel_analysis(
        self,
        *,
        data: np.ndarray | None = None,
        correlation_matrix: np.ndarray | None = None,
        n_samples: int | None = None,
        n_iter: int = 500,
        percentile: float | None = 95.0,
        method: Literal["pca", "paf", "smc"] = "pca",
        random_state: int | None = None,
        verbose: bool = True,
    ) -> int:
        """
        Parallel analysis to estimate the number of factors/dimensions.

        You should prefer passing `data`, because n_samples is then known.
        If you pass `correlation_matrix`, you must also pass `n_samples`.

        Parameters
        ----------
        data : np.ndarray, optional
            Raw data array (n_samples, n_features).
        correlation_matrix : np.ndarray, optional
            Precomputed correlation matrix (p, p).
        n_samples : int, optional
            Number of observations used to compute `correlation_matrix`. Required if `data` is None.
        n_iter : int
            Number of random simulations.
        percentile : float or None
            Percentile of the simulated eigenvalue distribution to compare
            against (commonly 95). Pass None to use the simulated mean.
        method : {"pca", "paf", "smc"}
            PCA compares eigenvalues of the full correlation matrices. PAF
            compares eigenvalues of reduced matrices with iterated one-factor
            communalities. SMC uses squared multiple correlations on the
            reduced-matrix diagonal without iteration. Each is computed
            separately for observed and null data.
        random_state : int, optional
            Seed for reproducibility.
        verbose : bool
            If True, prints the estimated number of dimensions.

        Returns
        -------
        int
            Estimated number of factors/dimensions.
        """

        if data is None and correlation_matrix is None:
            raise ValueError("Provide either `data` or `correlation_matrix`.")
        if data is not None and correlation_matrix is not None:
            raise ValueError("Provide only one of `data` or `correlation_matrix`, not both.")
        if (
            isinstance(n_iter, bool)
            or not isinstance(n_iter, (int, np.integer))
            or n_iter < 1
        ):
            raise ValueError("`n_iter` must be a positive integer.")
        if percentile is not None:
            if (
                isinstance(percentile, bool)
                or not isinstance(percentile, (int, float, np.integer, np.floating))
            ):
                raise TypeError("`percentile` must be a numeric value between 0 and 100 or None.")
            if not np.isfinite(percentile) or not 0 <= percentile <= 100:
                raise ValueError("`percentile` must be between 0 and 100 or None.")
        if not isinstance(method, str) or method.lower() not in ("pca", "paf", "smc"):
            raise ValueError("`method` must be 'pca', 'paf', or 'smc'.")
        method = method.lower()

        rng = np.random.default_rng(random_state)

        # Determine observed correlation matrix and shapes
        if data is not None:
            if not isinstance(data, np.ndarray):
                raise TypeError("`data` must be a NumPy array.")
            if data.ndim != 2:
                raise ValueError(
                    "`data` must be a 2D array of shape (n_samples, n_features)."
                )
            n_samples_obs, p = data.shape
            if n_samples_obs < 3:
                raise ValueError("`data` must contain at least three observations.")
            if p < 2:
                raise ValueError("`data` must contain at least two variables.")
            if not np.issubdtype(data.dtype, np.number):
                raise TypeError("`data` must contain numeric values.")
            if np.iscomplexobj(data) or not np.all(np.isfinite(data)):
                raise ValueError("`data` must contain finite real values.")
            if np.any(np.std(data, axis=0) == 0):
                raise ValueError("`data` must not contain zero-variance variables.")
            R_obs = np.corrcoef(data, rowvar=False)
        else:
            self._validate_correlation_matrix(correlation_matrix)
            if (
                isinstance(n_samples, bool)
                or not isinstance(n_samples, (int, np.integer))
                or n_samples < 3
            ):
                raise ValueError(
                    "When passing `correlation_matrix`, `n_samples` must be an "
                    "integer of at least 3."
                )
            p = correlation_matrix.shape[0]
            n_samples_obs = n_samples
            R_obs = correlation_matrix

        if method in ("paf", "smc") and n_samples_obs <= p:
            raise ValueError(f"{method.upper()} parallel analysis requires more observations than variables.")

        # Both reduced-matrix methods estimate communalities afresh for each matrix.
        if method == "paf":
            obs_eigs, observed_converged, observed_iterations = (
                self._paf_reduced_eigenvalues(R_obs)
            )
        elif method == "smc":
            obs_eigs = self._smc_reduced_eigenvalues(R_obs)
        else:
            obs_eigs = np.linalg.eigvalsh(R_obs)[::-1]

        # Simulate eigenvalues under the null (uncorrelated variables)
        sim_eigs = np.empty((n_iter, p), dtype=float)
        null_nonconverged = 0

        for i in range(n_iter):
            X = rng.standard_normal(size=(n_samples_obs, p))
            R = np.corrcoef(X, rowvar=False)
            if method == "paf":
                sim_eigs[i], converged, _ = self._paf_reduced_eigenvalues(R)
                null_nonconverged += not converged
            elif method == "smc":
                sim_eigs[i] = self._smc_reduced_eigenvalues(R)
            else:
                sim_eigs[i] = np.linalg.eigvalsh(R)[::-1]

        # Compare rank-matched observed and null eigenvalues.
        sim_thresh = (
            sim_eigs.mean(axis=0) if percentile is None
            else np.percentile(sim_eigs, percentile, axis=0)
        )

        # Retain leading roots only; later crossings do not add factors.
        k_hat = self._consecutive_above(obs_eigs, sim_thresh)

        # Store results for later inspection
        self.parallel_analysis_results_ = {
            "n_samples": n_samples_obs,
            "n_features": p,
            "n_iter": n_iter,
            "method": method,
            "percentile": percentile,
            "reference": "mean" if percentile is None else f"{percentile:g}th percentile",
            "observed_eigenvalues": obs_eigs,
            "simulated_reference_eigenvalues": sim_thresh,
            "comparison_rule": "consecutive_from_largest",
            "k_hat": k_hat,
        }
        if percentile is not None:
            self.parallel_analysis_results_["simulated_percentile_eigenvalues"] = sim_thresh
        if method == "paf":
            self.parallel_analysis_results_.update({
                "observed_paf_converged": observed_converged,
                "observed_paf_iterations": observed_iterations,
                "null_paf_nonconverged": null_nonconverged,
            })

        if verbose:
            reference = "mean" if percentile is None else f"{percentile:g}th pct"
            print(f"Parallel analysis ({method.upper()}, {reference}, n_iter={n_iter}): k = {k_hat}")
        return k_hat
