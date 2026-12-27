"""Tools to build the coefficients of common and group-specific terms."""

import numpy as np
import pymc as pm
import pytensor.tensor as pt
from pymc.distributions.continuous import get_tau_sigma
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

ZERO_SUM_GROUP = "ZeroSumGroup"


class ZeroSumGroupTransform(ZeroSumTransform):
    """Use orthonormal contrasts across the fitted groups."""

    def __init__(self, factor_ndim, noncentered):
        super().__init__((0,))
        self.factor_ndim = factor_ndim
        self.noncentered = noncentered

    def standardize(self, value, *inputs):
        return value / inputs[1]

    def forward(self, value, *inputs):
        if self.noncentered:
            value = self.standardize(value, *inputs)
        flattened = value.reshape((-1, *value.shape[self.factor_ndim :]))
        return super().forward(flattened, *inputs)

    def backward(self, value, *inputs):
        contrasts = super().backward(value, *inputs)
        if self.noncentered:
            contrasts = contrasts * inputs[1]
        return contrasts.reshape((*inputs[2], *value.shape[1:]))

    def log_jac_det(self, value, *inputs):
        if self.noncentered:
            return value.shape[0] * pt.sum(pt.log(inputs[1]))
        return value.sum().zeros_like()


def zero_sum_group_dist(sigma, group_shape, *args):
    *degrees, _size = args
    groups = pt.prod(group_shape)
    normal = pm.ZeroSumNormal.dist(support_shape=(groups,), size=sigma.shape)
    # Rescale the projected Gaussian to give every group the requested marginal scale.
    scale = sigma / pt.sqrt(1 - 1 / groups)
    if degrees:
        (nu,) = degrees
        scale = scale * pt.sqrt(nu / pm.ChiSquared.dist(nu, size=sigma.shape))
    return pt.moveaxis(normal * scale[..., None], -1, 0).reshape((*group_shape, *sigma.shape))


def zero_sum_group_logp(value, sigma, group_shape, *degrees):
    groups = pt.prod(group_shape)
    contrasts = groups - 1
    axes = tuple(range(value.ndim - sigma.ndim))
    scale = sigma / pt.sqrt(1 - 1 / groups)
    radius_squared = pt.sum(pt.square(value / scale), axis=axes)
    if degrees:
        (nu,) = degrees
        logp = (
            pt.gammaln((nu + contrasts) / 2)
            - pt.gammaln(nu / 2)
            - contrasts * (pt.log(nu * np.pi) / 2 + pt.log(scale))
            - (nu + contrasts) / 2 * pt.log1p(radius_squared / nu)
        )
        logp = check_parameters(logp, nu > 0, msg="nu > 0")
    else:
        logp = -contrasts * (np.log(2 * np.pi) / 2 + pt.log(scale)) - radius_squared / 2
    atol = 1e-9 if value.dtype == "float64" else 1e-4
    logp = pt.switch(pt.isclose(value.mean(axis=axes), 0, atol=atol), logp, -np.inf)
    return check_parameters(logp.sum(), sigma > 0, msg="sigma > 0")


def build_zero_sum_group(prior, label, kwargs, dims, shape, factor_ndim, noncentered, model):
    message = f"Zero-sum prior for '{label}'"
    if prior.dist is not None or prior.name not in ("Normal", "StudentT"):
        raise ValueError(f"{message} requires a built-in Normal or StudentT prior.")
    if np.prod(shape[:factor_ndim]) < 2:
        raise ValueError(f"{message} requires at least two fitted groups.")

    mu = kwargs.get("mu", 0)
    if isinstance(mu, pt.Variable) or np.any(mu != 0):
        raise ValueError(f"{message} requires a fixed zero location.")

    student_t = prior.name == "StudentT"
    precision = "lam" if student_t else "tau"
    allowed = {"mu", "sigma", precision}
    if student_t:
        allowed.add("nu")
        if "nu" not in kwargs:
            raise ValueError(f"{message} requires StudentT degrees of freedom (nu).")
    unsupported = kwargs.keys() - allowed
    if unsupported:
        raise ValueError(f"{message} received unsupported arguments {sorted(unsupported)}.")

    scale_arg = kwargs.get("sigma", kwargs.get(precision))
    use_offsets = noncentered and isinstance(scale_arg, pt.TensorVariable)
    _, sigma = get_tau_sigma(kwargs.get(precision), kwargs.get("sigma"))
    params = [sigma]
    if student_t:
        params.append(pt.as_tensor_variable(kwargs["nu"]))

    batch_shape = shape[factor_ndim:]
    for index, param in enumerate(params):
        group_ndim = max(0, param.ndim - len(batch_shape))
        if not all(param.type.broadcastable[:group_ndim]):
            raise ValueError(
                f"{message} requires scale and degrees of freedom shared across groups."
            )
        params[index] = pt.broadcast_to(param.squeeze(axis=tuple(range(group_ndim))), batch_shape)

    sigma, *degrees = params
    group_shape = np.asarray(shape[:factor_ndim], dtype="int64")
    batch_dims = [f"b{i}" for i in range(len(batch_shape))]
    batch_axes = ",".join(batch_dims)
    output_axes = ",".join([*(f"g{i}" for i in range(factor_ndim)), *batch_dims])
    signature = f"({batch_axes}),(f)" + (f",({batch_axes})" if student_t else "")
    with model:
        rv = pm.CustomDist(
            label,
            sigma,
            group_shape,
            *degrees,
            dist=zero_sum_group_dist,
            logp=zero_sum_group_logp,
            signature=f"{signature}->({output_axes})",
            class_name=ZERO_SUM_GROUP,
            dims=dims,
            transform=ZeroSumGroupTransform(factor_ndim, use_offsets),
        )
    if use_offsets:
        model.__bambi_attrs__["offset_terms"].append(label)
    return rv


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
    if prior.zero_sum:
        if not dims_factor:
            raise ValueError("zero_sum=True is only supported for group-specific coefficients.")
        return build_zero_sum_group(
            prior, label, kwargs, dims, shape, len(dims_factor), effective_noncentered, model
        )
    return build_coefficient_rv(prior, label, kwargs, dims, effective_noncentered, model)
