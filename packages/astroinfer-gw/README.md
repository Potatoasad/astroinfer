# astroinfer-gw

Gravitational-wave models for astroinfer.

- `astroinfer_gw.gwmockcat` is a GWMockCat-style measurement process (Farah et al. 2023,
  App. A) with effective spins added: `GWParams` for the source parameters, `GWMockCatData` for
  the data, `GWMockCatMeasurement` for $\mathcal{L}(d\mid\theta)$, and `ToyOptimalSNR`, the toy model of
  the optimal SNR that the measurement uses by default.
- `astroinfer_gw.physics` has general source physics: chirp mass and mass ratios, effective
  spins, the luminosity distance $d_L(z)$, and the projection factor.
- `astroinfer_gw.populations` has the NumPyro distributions a population over `GWParams` needs
  that NumPyro lacks: `PowerLaw`, a truncated power law with closed-form CDF and inverse CDF;
  `PowerLawRedshift`, $p(z)\propto \frac{dV_c}{dz}(1+z)^{\lambda-1}$ tabulated on a redshift
  grid; and `ProjectionFactor`, the isotropic $\Theta\sim\mathrm{Beta}(2,4)$ with a polynomial
  CDF. It also has `PairedPopulation`, a core law over one source whose mass ratio depends on its
  primary mass, $p(\theta) = p(m_1)\,p(q\mid m_1)\prod_f p_f(\theta_f)$, with every other field
  independent.

A population that depends on hyperparameters is a function that returns a law:

```python
import astroinfer as ai
import numpyro.distributions as dist
from astroinfer import parameter_dataclass
from astroinfer_gw.gwmockcat import GWMockCatMeasurement, GWParams
from astroinfer_gw.populations import PairedPopulation, PowerLaw, PowerLawRedshift, ProjectionFactor

measurement = GWMockCatMeasurement()

@parameter_dataclass
class Hyper:
    alpha: float
    beta: float
    lamb: float

def population(L):
    return PairedPopulation(
        GWParams, lambda m1: PowerLaw(L.beta, 5.0 / m1, 1.0),
        mass_1_source=PowerLaw(L.alpha, 5.0, 80.0),
        redshift=PowerLawRedshift(L.lamb, z_max=1.5),
        projection_factor=ProjectionFactor(),
        chi_1=dist.Uniform(0.0, 1.0), chi_2=dist.Uniform(0.0, 1.0),
        cos_tilt_1=dist.Uniform(-1.0, 1.0), cos_tilt_2=dist.Uniform(-1.0, 1.0),
    )

theta = population(Hyper(alpha=-2.35, beta=1.1, lamb=2.7)).sample(key=0, N=1000)
```

`ai.conditional(population, input_type=Hyper, output_type=GWParams)` makes the function a
conditional law, for a batch of hyperparameters with named axes. Draws that are differentiable in
the hyperparameters come from a fixed-randomness discretization such as
`ai.discretize(population(L), rule=ai.Sobol(4096), key=0)`, which uses the inverse CDF of every
field.

The notebooks in [`notebooks/gw/`](../../notebooks/gw) build a mock catalog with this
measurement process and run population inference on it.
