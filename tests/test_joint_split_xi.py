"""``joint_model(split_xi=True)``: same target, two sites (§10, mass structure).

Splitting the latent ``xi`` into a nonlinear block and a whitened remainder
exists only so that NumPyro's structured ``dense_mass`` — which groups by site
name — can put a dense block over the nonlinear timing axes without dragging
the whitened linear and GP coordinates in with them. It must therefore be a
pure re-partition: the target density, the transport and the decode are
unchanged, and only the site boundary moves.

These tests pin exactly that, because a silent change of target here would be
invisible in a posterior and fatal to the result.
"""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

pytest.importorskip("jug")
pytest.importorskip("discovery")
pytest.importorskip("numpyro")

import discovery as ds
from numpyro.infer.util import log_density
from test_decentered_model import _COMPONENTS, _NOISE, _DiscoveryPulsar

import nltiming.sampling as nlts
from nltiming import TimingInference
from nltiming.nonlinear_timing_model import TimingSpec

_PRIORS = {
    r".*red_noise_log10_A.*": [-18.0, -12.0],
    r".*red_noise_gamma.*": [1.0, 7.0],
}


@pytest.fixture(autouse=True)
def _metamath():
    ds.config(kernels="metamath")


def _joint_setup(*, split_xi):
    # The duck's engine is a LinearModel, so it declares every fitpar
    # identically linear and the nonlinear block would be empty. Name the
    # linear set explicitly so the split has something to separate: DM stands
    # in for the whitened block, (Offset, F1) for the nonlinear axes.
    ntm = TimingSpec(
        engines="jug",
        inference=TimingInference.sample_all(),
        identically_linear=["DM"],
        name="timing",
    )
    ctx = ntm.for_pulsar(_DiscoveryPulsar())
    likelihood = ds.PulsarLikelihood(
        [
            ctx.pulsar.residuals,
            ds.makenoise_measurement_simple(ctx.pulsar, _NOISE),
            ds.makegp_fourier(ctx.pulsar, ds.powerlaw, _COMPONENTS, name="red_noise"),
            *ctx.discovery_signals(joint=True),
        ]
    )
    model = nlts.numpyro.joint_model(likelihood, ctx, priors=_PRIORS, split_xi=split_xi)
    return ctx, model


def test_split_xi_partitions_the_transport_exactly():
    """The two index sets tile ``range(dimension)`` once, and the nonlinear one
    holds exactly the sampled fitpars that are not identically linear."""
    ctx, model = _joint_setup(split_xi=True)
    dim = int(model.transport.dimension)
    nl = np.asarray(model.xi_nonlinear_index)
    lin = np.asarray(model.xi_linear_index)

    assert nl.size + lin.size == dim
    assert sorted(np.concatenate([nl, lin]).tolist()) == list(range(dim))
    assert nl.size > 0

    tslice = model.transport.index[ctx.joint_site]
    linear_names = frozenset(ctx.identically_linear)
    expected = [
        tslice.start + i
        for i, name in enumerate(ctx.sampled_all)
        if name not in linear_names
    ]
    assert nl.tolist() == expected
    # Every GP coefficient position is on the whitened side: the whitening is
    # exact there, so a dense block over them would be pure cost.
    coeff = set(range(dim)) - set(range(tslice.start, tslice.stop))
    assert coeff <= set(lin.tolist())


def test_split_xi_leaves_the_density_unchanged():
    """``log_density`` agrees to 1e-10 between the split and unsplit models over
    several ``(xi, eta)`` draws. The split must be a re-partition, not a
    reparameterisation."""
    _, plain = _joint_setup(split_xi=False)
    _, split = _joint_setup(split_xi=True)

    dim = int(plain.transport.dimension)
    assert int(split.transport.dimension) == dim
    nl = np.asarray(split.xi_nonlinear_index)
    lin = np.asarray(split.xi_linear_index)

    rng = np.random.default_rng(20260919)
    deltas = []
    for a, g in ((-15.5, 2.0), (-14.5, 3.2), (-13.5, 5.0)):
        eta = {
            "J1234+5678_red_noise_log10_A": float(a),
            "J1234+5678_red_noise_gamma": float(g),
        }
        for _ in range(3):
            xi = rng.standard_normal(dim)
            lp_plain, _ = log_density(
                plain, (), {}, {plain.xi_site: jnp.asarray(xi), **eta}
            )
            lp_split, _ = log_density(
                split,
                (),
                {},
                {
                    split.xi_nonlinear_site: jnp.asarray(xi[nl]),
                    split.xi_linear_site: jnp.asarray(xi[lin]),
                    **eta,
                },
            )
            deltas.append(abs(float(lp_plain) - float(lp_split)))

    assert max(deltas) < 1e-10, deltas


def test_split_xi_exposes_no_single_vector_site():
    """``xi_site`` is None under the split, so consumers that need one vector
    site (the geometry Hessian kernel) fail loudly rather than silently reading
    half the basis."""
    from nltiming.geometry import _require_site_metadata

    _, split = _joint_setup(split_xi=True)
    assert split.xi_site is None
    with pytest.raises(TypeError, match="split_xi=True"):
        _require_site_metadata(split)


def test_unsplit_model_exposes_no_split_metadata():
    """The default build is untouched: one site, no split attributes set."""
    _, plain = _joint_setup(split_xi=False)
    assert isinstance(plain.xi_site, str)
    assert plain.xi_nonlinear_site is None
    assert plain.xi_linear_site is None
    assert plain.xi_nonlinear_index is None
    assert plain.xi_linear_index is None


def test_nuts_init_values_follow_model_sites():
    """``nuts`` zeros the model's actual ``xi`` site(s), not ``latent_name``."""
    ctx, split = _joint_setup(split_xi=True)
    split_init = nlts.numpyro._nuts_init_values(split, ctx)
    assert set(split_init) == {split.xi_nonlinear_site, split.xi_linear_site}
    assert tuple(split_init[split.xi_nonlinear_site].shape) == (
        int(split.xi_nonlinear_index.size),
    )
    assert tuple(split_init[split.xi_linear_site].shape) == (
        int(split.xi_linear_index.size),
    )
    np.testing.assert_array_equal(split_init[split.xi_nonlinear_site], 0.0)
    np.testing.assert_array_equal(split_init[split.xi_linear_site], 0.0)

    _, plain = _joint_setup(split_xi=False)
    plain_init = nlts.numpyro._nuts_init_values(plain, ctx)
    assert set(plain_init) == {plain.xi_site}
    assert tuple(plain_init[plain.xi_site].shape) == (int(plain.transport.dimension),)
    np.testing.assert_array_equal(plain_init[plain.xi_site], 0.0)


def test_joint_model_multi_builds_with_a_plain_reference():
    # A string reference must not need Discovery's class-tracking support.
    ntm = TimingSpec(
        engines="jug", inference=TimingInference.sample_all(), name="timing"
    )
    ctx = ntm.for_pulsar(_DiscoveryPulsar())
    likelihood = ds.PulsarLikelihood(
        [
            ctx.pulsar.residuals,
            ds.makenoise_measurement_simple(ctx.pulsar, _NOISE),
            ds.makegp_fourier(ctx.pulsar, ds.powerlaw, _COMPONENTS, name="red_noise"),
            *ctx.discovery_signals(joint=True),
        ]
    )
    model = nlts.numpyro.joint_model_multi([likelihood], [ctx], priors=_PRIORS)
    assert len(model.transports) == 1
