import math
from typing import List, Tuple

import torch
import torch.nn as nn


class ModifiedMLP(nn.Module):
    """Modified MLP with gating mechanism (JAX-style initialization)."""

    def __init__(self, layers: List[int], activation: str = "tanh", seed: int = 0) -> None:
        super().__init__()
        self.activation_fn = torch.relu if activation == "relu" else torch.tanh

        self.U1 = nn.Linear(layers[0], layers[1])
        self.U2 = nn.Linear(layers[0], layers[1])

        self.hidden_layers = nn.ModuleList()
        for i in range(len(layers) - 1):
            self.hidden_layers.append(nn.Linear(layers[i], layers[i + 1]))

        self._reset_parameters(seed)

    def _xavier_normal(self, layer: nn.Linear, generator: torch.Generator) -> None:
        fan_in = layer.in_features
        fan_out = layer.out_features
        std = math.sqrt(2.0 / (fan_in + fan_out))
        with torch.no_grad():
            layer.weight.normal_(0.0, std, generator=generator)
            if layer.bias is not None:
                layer.bias.zero_()

    def _reset_parameters(self, seed: int) -> None:
        # Mimic JAX split-key behavior by using a base generator to seed per-layer generators.
        base_gen = torch.Generator().manual_seed(seed)

        u1_generator = torch.Generator().manual_seed(12345)
        u2_generator = torch.Generator().manual_seed(54321)
        self._xavier_normal(self.U1, u1_generator)
        self._xavier_normal(self.U2, u2_generator)

        for layer in self.hidden_layers:
            layer_seed = torch.randint(0, 2**31 - 1, (1,), generator=base_gen).item()
            layer_gen = torch.Generator().manual_seed(layer_seed)
            self._xavier_normal(layer, layer_gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        U = self.activation_fn(self.U1(x))
        V = self.activation_fn(self.U2(x))

        for layer in self.hidden_layers[:-1]:
            outputs = self.activation_fn(layer(x))
            x = outputs * U + (1.0 - outputs) * V

        return self.hidden_layers[-1](x)


class PIDeepONet(nn.Module):
    """Physics-informed DeepONet for 1D Burgers equation."""

    def __init__(self, branch_layers: List[int], trunk_layers: List[int], activation: str = "tanh") -> None:
        super().__init__()
        self.branch_net = ModifiedMLP(branch_layers, activation, seed=1234)
        self.trunk_net = ModifiedMLP(trunk_layers, activation, seed=4321)

    def forward(self, u: torch.Tensor, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        B = self.branch_net(u)
        tx = torch.cat([t, x], dim=-1)
        T = self.trunk_net(tx)
        return torch.sum(B * T, dim=-1, keepdim=True)


def _to_jax_params(mod_mlp: ModifiedMLP) -> Tuple[list, "jnp.ndarray", "jnp.ndarray", "jnp.ndarray", "jnp.ndarray"]:
    import jax.numpy as jnp

    layer_params = []
    for layer in mod_mlp.hidden_layers:
        W = layer.weight.detach().cpu().numpy().T
        b = layer.bias.detach().cpu().numpy()
        layer_params.append((jnp.array(W), jnp.array(b)))

    U1 = jnp.array(mod_mlp.U1.weight.detach().cpu().numpy().T)
    b1 = jnp.array(mod_mlp.U1.bias.detach().cpu().numpy())
    U2 = jnp.array(mod_mlp.U2.weight.detach().cpu().numpy().T)
    b2 = jnp.array(mod_mlp.U2.bias.detach().cpu().numpy())
    return (layer_params, U1, b1, U2, b2)


def _jax_modified_mlp_apply(params, inputs, activation):
    import jax.numpy as jnp

    layer_params, U1, b1, U2, b2 = params
    U = activation(jnp.dot(inputs, U1) + b1)
    V = activation(jnp.dot(inputs, U2) + b2)

    for W, b in layer_params[:-1]:
        outputs = activation(jnp.dot(inputs, W) + b)
        inputs = outputs * U + (1.0 - outputs) * V

    W_last, b_last = layer_params[-1]
    return jnp.dot(inputs, W_last) + b_last


def parity_check() -> float:
    """Compare PyTorch and JAX forward outputs for random inputs."""
    try:
        import jax.numpy as jnp
    except ImportError as exc:
        raise RuntimeError("JAX is required for parity_check()") from exc

    torch.manual_seed(0)
    batch = 4
    m = 16

    branch_layers = [m, 100, 100, 100, 100, 100, 100, 100]
    trunk_layers = [2, 100, 100, 100, 100, 100, 100, 100]
    model = PIDeepONet(branch_layers, trunk_layers, activation="tanh")
    model.eval()

    u = torch.rand(batch, m)
    t = torch.rand(batch, 1)
    x = torch.rand(batch, 1)
    torch_out = model(u, t, x).detach().cpu().numpy()

    branch_params = _to_jax_params(model.branch_net)
    trunk_params = _to_jax_params(model.trunk_net)

    u_j = jnp.array(u.detach().cpu().numpy())
    tx_j = jnp.array(torch.cat([t, x], dim=-1).detach().cpu().numpy())

    B = _jax_modified_mlp_apply(branch_params, u_j, jnp.tanh)
    T = _jax_modified_mlp_apply(trunk_params, tx_j, jnp.tanh)
    jax_out = jnp.sum(B * T, axis=-1, keepdims=True)

    diff = torch_out - jax_out.astype(torch_out.dtype)
    return float(jnp.max(jnp.abs(diff)))


if __name__ == "__main__":
    max_abs_diff = parity_check()
    print(f"Max abs diff (PyTorch vs JAX): {max_abs_diff:.3e}")
