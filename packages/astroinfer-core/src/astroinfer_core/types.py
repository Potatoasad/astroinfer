"""Type aliases shared by the core modules."""
from jax import Array

type AxisName = str
type Axes = tuple[AxisName, ...]
type Shape = tuple[int, ...]
type Key = Array | int
type Index = int | slice | Array
type AxisSelector = str | int | tuple[str | int, ...] | None
type FieldPath = str
