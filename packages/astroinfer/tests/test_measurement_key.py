"""Randomness is explicit: distributions store no key and sample needs one."""
from dataclasses import dataclass

import jax
import numpy as np
import pytest
from astroinfer import MeasurementProcess, parameter_dataclass


@parameter_dataclass
class Theta:
    x: float


@parameter_dataclass
class Obs:
    y: float


class Toy(MeasurementProcess):
    parameter_type = Theta
    data_type = Obs

    def sample_single(self, theta, key):
        return Obs(y=theta.x + jax.random.normal(key))


@dataclass
class ToyWithFields(Toy):
    sigma: float


class ToyCustomInit(Toy):
    def __init__(self, sigma):  # does not call super().__init__()
        self.sigma = sigma


def test_sample_requires_a_key():
    with pytest.raises(TypeError, match="explicit key"):
        Toy().sample(Theta(x=np.zeros(3)))


def test_no_key_is_stored():
    for m in (Toy(), ToyWithFields(sigma=1.0), ToyCustomInit(sigma=1.0)):
        assert not hasattr(m, "key")
        assert not hasattr(m, "seed")


def test_key_forms_agree_and_reproduce():
    m = Toy()
    theta = Theta(x=np.zeros(5))
    a = m.sample(theta, jax.random.key(3))
    b = m.sample(theta, key=jax.random.key(3))
    c = m.sample(theta, 3)
    np.testing.assert_array_equal(a.y, b.y)
    np.testing.assert_array_equal(a.y, c.y)
    m.sample(theta, np.random.default_rng(0))
    assert not np.allclose(a.y, m.sample(theta, 4).y)


def test_custom_init_without_super_samples():
    m = ToyCustomInit(sigma=1.0)
    d1 = m.sample(Theta(x=np.zeros(3)), 0)
    d2 = m.sample(Theta(x=np.zeros(3)), 1)
    assert not np.allclose(d1.y, d2.y)


def test_instances_stay_hashable():
    hash(Toy())


def test_draws_follow_named_axes():
    m = Toy()
    theta = Theta(x=np.zeros(4), batch_axes=("event",))
    d = m.sample(theta, key=0, N=3, axis="noise")
    assert d.batch_axes == ("event", "noise")
    assert d.batch_shape == (4, 3)


def test_core_type_names():
    assert Toy().input_type is Theta and Toy().output_type is Obs
