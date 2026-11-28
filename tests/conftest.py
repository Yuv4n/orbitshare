import jax
import pytest
from hypothesis import settings

# Reference computations run in float64. Float32 behaviour is tested
# explicitly by passing float32 arrays (tests/test_numerics.py).
jax.config.update("jax_enable_x64", True)

settings.register_profile("ci", max_examples=200, deadline=None)
settings.register_profile("dev", max_examples=50, deadline=None)
settings.load_profile("ci")


@pytest.fixture
def key() -> jax.Array:
    return jax.random.PRNGKey(0)
