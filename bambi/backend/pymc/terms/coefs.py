"""Tools to build the coefficients of common and group-specific terms."""

import numpy as np
import pymc as pm
import pytensor.tensor as pt
from pymc.distributions.dist_math import check_parameters
from pymc.distributions.transforms import ZeroSumTransform

from bambi.backend.pymc.types import Dims
from bambi.backend.pymc.utils import get_distribution_from_prior, loc_scale_transform
from bambi.parameters import Marginal
from bambi.priors import Prior

# LocScaleTransform expects location and scale as the last two inputs of the PyMC RV.
# The following distributions support it.
NONCENTERED_DISTRIBUTIONS = {
    "Normal": pm.Normal,
    "StudentT": pm.StudentT,
    "Laplace": pm.Laplace,
    "Cauchy": pm.Cauchy,
    "Logistic": pm.Logistic,
    "Gumbel": pm.Gumbel,
    "Moyal": pm.Moyal,
    "SkewStudentT": pm.SkewStudentT,
}

ZERO_SUM_STUDENT_T = "ZeroSumStudentT"


class ZeroSumStudentTTransform(ZeroSumTransform):
    """Use standardized, orthonormal contrasts as the sampling coordinates."""

    name = "zerosum_locscale"

    def __init__(self):
        super().__init__((-1,))

    def standardize(self, value, *inputs):
        return value / inputs[2]

    def forward(self, value, *inputs):
        return super().forward(self.standardize(value, *inputs))

    def backward(self, value, *inputs):
        return super().backward(value) * inputs[2]

    def log_jac_det(self, value, *inputs):
        return (inputs[3] - 1) * pt.log(inputs[2])


def zero_sum_student_t_dist(nu, sigma, groups, size):
    # A common chi-square draw makes every projection of the Gaussian vector Student-T.
    normal = pm.ZeroSumNormal.dist(support_shape=(groups,), size=size)
    radial = pm.ChiSquared.dist(nu, size=size)
    # Centering a unit Gaussian gives each group variance (G - 1) / G.
    return sigma * normal * pt.sqrt(nu / ((1 - 1 / groups) * radial))[..., None]


def zero_sum_student_t_logp(value, nu, sigma, groups):
    # On its (G - 1)-dimensional support the prior is an isotropic multivariate Student-T.
    contrasts = groups - 1
    scale = sigma / pt.sqrt(1 - 1 / groups)
    radius_squared = pt.sum(pt.square(value / scale), axis=-1)
    logp = (
        pt.gammaln((nu + contrasts) / 2)
        - pt.gammaln(nu / 2)
        - contrasts * (pt.log(nu * np.pi) / 2 + pt.log(scale))
        - (nu + contrasts) / 2 * pt.log1p(radius_squared / nu)
    )
    atol = 1e-9 if value.dtype == "float64" else 1e-4
    logp = pt.switch(pt.isclose(value.mean(axis=-1), 0, atol=atol), logp, -np.inf)
    return check_parameters(logp, nu > 0, sigma > 0, msg="nu > 0, sigma > 0")


def align_prior_arg(value: np.ndarray, shape: tuple[int, ...], group_specific=False) -> np.ndarray:
    """Align a prior argument without expanding axes shared by several coefficients."""
    if value.size == 1:
        return value.reshape(())

    if value.shape == shape:
        return value

    if value.size == np.prod(shape):
        # Flat arguments follow coordinate order, e.g. (G * C * K, ) -> (G, C, K).
        return value.reshape(shape)

    if not group_specific and value.shape == shape[: value.ndim]:
        # Share column scales across K outputs, e.g. (C, ) -> (C, 1) for target (C, K).
        return value.reshape(value.shape + (1,) * (len(shape) - value.ndim))

    if np.broadcast_shapes(value.shape, shape) != shape:
        raise ValueError(f"Cannot broadcast prior argument with shape {value.shape} to {shape}.")

    return value


def build_coefficient_rv(prior, label, kwargs, dims, noncentered, model: pm.Model) -> pt.Variable:
    """Register coefficients, sampled as standardized offsets if they are noncentered."""
    dist = get_distribution_from_prior(prior)

    # With a fixed location and scale there is nothing to gain from the offsets.
    if not noncentered or not any(isinstance(v, pt.TensorVariable) for v in kwargs.values()):
        with model:
            return dist(label, **kwargs, dims=dims)

    if dist not in NONCENTERED_DISTRIBUTIONS.values():
        raise NotImplementedError(
            f"Non-centered parametrization is not supported for {prior.name} priors. "
            f"Supported priors are {', '.join(NONCENTERED_DISTRIBUTIONS)}. "
            "Set noncentered=False on the prior."
        )

    with model:
        rv = dist(label, **kwargs, dims=dims, transform=loc_scale_transform)
    model.__bambi_attrs__["offset_terms"].append(label)
    return rv


def build_distribution(
    prior: Prior,
    label: str,
    dims_factor: Dims,
    dims_expr: Dims,
    dims_output: Dims,
    noncentered: bool,
    hyperprior_aliases: dict[str, str] | None,
    model: pm.Model,
) -> pt.Variable:
    """Build prior distributions for common and group-specific effects.

    For common effects, this function builds only the hyperpriors. For group-specific
    effects, it builds both the coefficients and their hyperpriors, which are shared
    across groups.
    """
    kwargs = {}
    hyperprior_aliases = hyperprior_aliases or {}
    # From slowest to fastest changing
    dims = dims_factor + dims_expr + dims_output
    shape = tuple(len(model.coords[dim]) for dim in dims)

    for name, value in prior.args.items():
        if isinstance(value, Prior):
            # A term's own hyperprior has a name like 1|g_sigma.
            hyperparam_label = f"{label}_{hyperprior_aliases.get(name, name)}"
            kwargs[name] = build_distribution(
                prior=value,
                label=hyperparam_label,
                dims_factor=tuple(),
                dims_expr=dims_expr,
                dims_output=dims_output,
                # Hyperpriors don't inherit the group-specific term's noncentered setting.
                noncentered=False,
                hyperprior_aliases=None,
                model=model,
            )
        elif isinstance(value, Marginal):
            # A shared parameter already exists under its own name or alias.
            kwargs[name] = model[value.label]
        elif isinstance(value, pt.Variable):
            kwargs[name] = value
        else:
            kwargs[name] = align_prior_arg(value, shape, group_specific=bool(dims_factor))

    effective_noncentered = prior.noncentered if prior.noncentered is not None else noncentered
    # This constraint applies to scalar effects with one grouping axis and shared parameters.
    if (
        effective_noncentered
        and prior.name == "StudentT"
        and prior.dist is None
        and len(dims_factor) == 1
        and dims == dims_factor
        and shape[0] > 1
        and kwargs.keys() in ({"nu", "sigma"}, {"mu", "nu", "sigma"})
        and isinstance(kwargs["sigma"], pt.TensorVariable)
        and kwargs["sigma"].ndim == np.ndim(kwargs["nu"]) == 0
        and not isinstance(kwargs.get("mu"), pt.Variable)
        and np.ndim(kwargs.get("mu", 0)) == 0
        and kwargs.get("mu", 0) == 0
    ):
        with model:
            rv = pm.CustomDist(
                label,
                kwargs["nu"],
                kwargs["sigma"],
                shape[0],
                dist=zero_sum_student_t_dist,
                logp=zero_sum_student_t_logp,
                signature="(),(),()->(g)",
                class_name=ZERO_SUM_STUDENT_T,
                dims=dims,
                transform=ZeroSumStudentTTransform(),
            )
        model.__bambi_attrs__["offset_terms"].append(label)
        return rv
    return build_coefficient_rv(prior, label, kwargs, dims, effective_noncentered, model)
