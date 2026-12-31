import logging
import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F  # noqa: N812
from transformers import GemmaForCausalLM
from transformers.models.auto import CONFIG_MAPPING


@dataclass
class SingleStreamConfig:
    """Self-contained config for the single-stream PI0 PyTorch model."""

    dtype: str = "bfloat16"
    action_expert_variant: str = "gemma_20m"
    action_dim: int = 32
    state_dim: int = 32
    z_vl_dim: int = 256
    action_horizon: int = 50
    pi05: bool = True


@dataclass
class ActionExpertConfig:
    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int


def _get_action_expert_config(variant: str) -> ActionExpertConfig:
    if variant == "dummy":
        return ActionExpertConfig(width=64, depth=4, mlp_dim=128, num_heads=8, num_kv_heads=1, head_dim=16)
    if variant == "gemma_20m":
        return ActionExpertConfig(width=512, depth=12, mlp_dim=2048, num_heads=8, num_kv_heads=1, head_dim=64)
    if variant == "gemma_300m":
        return ActionExpertConfig(width=1024, depth=18, mlp_dim=4096, num_heads=8, num_kv_heads=1, head_dim=256)
    if variant == "gemma_2b":
        return ActionExpertConfig(width=2048, depth=18, mlp_dim=16_384, num_heads=8, num_kv_heads=1, head_dim=256)
    raise ValueError(f"Unknown action expert variant: {variant}")


def get_safe_dtype(target_dtype, device_type):
    """Get a safe dtype for the given device type."""
    if device_type == "cpu":
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype


def create_sinusoidal_pos_embedding(
    time: torch.tensor, dimension: int, min_period: float, max_period: float, device="cpu"
) -> Tensor:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")

    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")

    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction

    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def sample_beta(alpha, beta, bsize, device):
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    dist = torch.distributions.Beta(alpha_t, beta_t)
    return dist.sample((bsize,))


def _build_action_config(action_expert_config: ActionExpertConfig, *, use_adarms: bool):
    return CONFIG_MAPPING["gemma"](
        head_dim=action_expert_config.head_dim,
        hidden_size=action_expert_config.width,
        intermediate_size=action_expert_config.mlp_dim,
        num_attention_heads=action_expert_config.num_heads,
        num_hidden_layers=action_expert_config.depth,
        num_key_value_heads=action_expert_config.num_kv_heads,
        vocab_size=257152,
        hidden_activation="gelu_pytorch_tanh",
        torch_dtype="float32",
        use_adarms=use_adarms,
        adarms_cond_dim=action_expert_config.width if use_adarms else None,
    )


def _set_precision(module: nn.Module, precision: str):
    if precision == "bfloat16":
        module.to(dtype=torch.bfloat16)
    elif precision == "float32":
        module.to(dtype=torch.float32)
        return
    else:
        raise ValueError(f"Invalid precision: {precision}")

    params_to_keep_float32 = [
        "vision_tower.vision_model.embeddings.patch_embedding.weight",
        "vision_tower.vision_model.embeddings.patch_embedding.bias",
        "vision_tower.vision_model.embeddings.position_embedding.weight",
        "input_layernorm",
        "post_attention_layernorm",
        "model.norm",
    ]

    for name, param in module.named_parameters():
        if any(selector in name for selector in params_to_keep_float32):
            param.data = param.data.to(dtype=torch.float32)


class PI0SingleStreamPytorch(nn.Module):
    """Single-stream variant that feeds a VL token plus action tokens into Gemma."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.pi05 = config.pi05

        action_expert_config = _get_action_expert_config(config.action_expert_variant)
        action_precision = config.dtype

        action_config_hf = _build_action_config(action_expert_config, use_adarms=self.pi05)

        self.action_model = GemmaForCausalLM(config=action_config_hf).model

        self.vl_proj = nn.Linear(config.z_vl_dim, action_expert_config.width)
        self.state_proj = nn.Linear(config.state_dim, action_expert_config.width)
        self.action_in_proj = nn.Linear(config.action_dim, action_expert_config.width)
        self.action_out_proj = nn.Linear(action_expert_config.width, config.action_dim)

        if self.pi05:
            self.time_mlp_in = nn.Linear(action_expert_config.width, action_expert_config.width)
            self.time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)
        else:
            self.action_time_mlp_in = nn.Linear(2 * action_expert_config.width, action_expert_config.width)
            self.action_time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)

        _set_precision(self.action_model, action_precision)

        torch.set_float32_matmul_precision("high")
        self.sample_actions = torch.compile(self.sample_actions, mode="max-autotune")

        self.gradient_checkpointing_enabled = False

        msg = "transformers_replace is not installed correctly. Please install it with `uv pip install transformers==4.53.2` and `cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/`."
        try:
            from transformers.models.siglip import check

            if not check.check_whether_transformers_replace_is_installed_correctly():
                raise ValueError(msg)
        except ImportError:
            raise ValueError(msg) from None

    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for memory optimization."""
        self.gradient_checkpointing_enabled = True
        self.action_model.gradient_checkpointing = True
        logging.info("Enabled gradient checkpointing for PI0SingleStreamPytorch model")

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing_enabled = False
        self.action_model.gradient_checkpointing = False
        logging.info("Disabled gradient checkpointing for PI0SingleStreamPytorch model")

    def is_gradient_checkpointing_enabled(self):
        """Check if gradient checkpointing is enabled."""
        return self.gradient_checkpointing_enabled

    def _apply_checkpoint(self, func, *args, **kwargs):
        """Apply gradient checkpointing if enabled."""
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    def sample_noise(self, shape, device):
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)

    def sample_time(self, bsize, device):
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        return time.to(dtype=torch.float32, device=device)

    def _project_zvl(self, zvl):
        """Project a precomputed z_vl token to the action width if needed."""
        if zvl.shape[-1] == self.vl_proj.out_features:
            return zvl
        if zvl.shape[-1] == self.vl_proj.in_features:
            return self.vl_proj(zvl)
        raise ValueError(
            f"Unexpected z_vl dimension {zvl.shape[-1]} (expected {self.vl_proj.in_features} or {self.vl_proj.out_features})"
        )

    def _compute_z_vl_token(self, zvl, state):
        z_token = self._project_zvl(zvl)
        if not self.pi05:
            z_token = z_token + self.state_proj(state)
        return z_token

    def _embed_noisy_actions(self, noisy_actions, timestep):
        def action_proj_func(noisy_actions):
            return self.action_in_proj(noisy_actions)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
        )
        time_emb = time_emb.type(dtype=timestep.dtype)

        if not self.pi05:
            time_emb = time_emb[:, None, :].expand_as(action_emb)
            action_time_emb = torch.cat([action_emb, time_emb], dim=2)

            def mlp_func(action_time_emb):
                x = self.action_time_mlp_in(action_time_emb)
                x = F.silu(x)
                return self.action_time_mlp_out(x)

            action_tokens = self._apply_checkpoint(mlp_func, action_time_emb)
            adarms_cond = None
        else:

            def time_mlp_func(time_emb):
                x = self.time_mlp_in(time_emb)
                x = F.silu(x)
                x = self.time_mlp_out(x)
                return F.silu(x)

            adarms_cond = self._apply_checkpoint(time_mlp_func, time_emb)
            action_tokens = action_emb
        return action_tokens, adarms_cond

    def _prepare_inputs(self, z_token, noisy_action_tokens):
        """Build sequence and attention: z only sees itself; actions see each other bidirectionally."""
        inputs = torch.cat([z_token[:, None, :], noisy_action_tokens], dim=1)

        bsz, seq_len = inputs.shape[0], inputs.shape[1]
        allow = torch.ones(bsz, seq_len, seq_len, dtype=torch.bool, device=inputs.device)
        allow[:, 0, 1:] = False  # z_token cannot attend to any action tokens
        attn_mask = torch.where(
            allow[:, None, :, :],
            torch.tensor(0.0, device=inputs.device),
            torch.tensor(-2.3819763e38, device=inputs.device),
        )

        position_ids = torch.arange(seq_len, device=inputs.device, dtype=torch.long)
        position_ids = position_ids[None, :].expand(bsz, -1)
        return inputs, attn_mask, position_ids

    def forward(self, z_vl, state, actions, noise=None, time=None) -> Tensor:

        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        z_token = self._compute_z_vl_token(z_vl, state)
        noisy_action_tokens, adarms_cond = self._embed_noisy_actions(x_t, time)
        inputs_embeds, attention_mask, position_ids = self._prepare_inputs(z_token, noisy_action_tokens)

        target_dtype = get_safe_dtype(
            torch.bfloat16 if self.config.dtype == "bfloat16" else torch.float32, inputs_embeds.device.type
        )
        inputs_embeds = inputs_embeds.to(dtype=target_dtype)

        def forward_func(inputs_embeds, attention_mask, position_ids, adarms_cond):
            outputs = self.action_model.forward(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                adarms_cond=adarms_cond,
            )
            return outputs.last_hidden_state

        hidden = self._apply_checkpoint(forward_func, inputs_embeds, attention_mask, position_ids, adarms_cond)

        action_hidden = hidden[:, 1:]
        action_hidden = action_hidden.to(dtype=torch.float32)

        def action_out_proj_func(action_hidden):
            return self.action_out_proj(action_hidden)

        v_t = self._apply_checkpoint(action_out_proj_func, action_hidden)
        return F.mse_loss(u_t, v_t, reduction="none")

    @torch.no_grad()
    def sample_actions(self, device, z_vl, state, noise=None, num_steps=10) -> Tensor:
        bsize = state.shape[0]
        if noise is None:
            actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
            noise = self.sample_noise(actions_shape, device)

        z_token = self._compute_z_vl_token(z_vl, state)

        dt = -1.0 / num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            v_t = self.denoise_step(z_token, x_t, expanded_time)
            x_t = x_t + dt * v_t
            time += dt
        return x_t

    def denoise_step(self, z_token, x_t, timestep):
        noisy_action_tokens, adarms_cond = self._embed_noisy_actions(x_t, timestep)
        inputs_embeds, attention_mask, position_ids = self._prepare_inputs(z_token, noisy_action_tokens)

        target_dtype = get_safe_dtype(
            torch.bfloat16 if self.config.dtype == "bfloat16" else torch.float32, inputs_embeds.device.type
        )
        inputs_embeds = inputs_embeds.to(dtype=target_dtype)

        outputs = self.action_model.forward(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            adarms_cond=adarms_cond,
        )
        hidden = outputs.last_hidden_state[:, 1:]
        hidden = hidden.to(dtype=torch.float32)
        return self.action_out_proj(hidden)


def _main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SingleStreamConfig(
        action_expert_variant="gemma_20m",
        action_dim=36,
        state_dim=38,
        z_vl_dim=256,
        action_horizon=10,
        dtype="float32",
        pi05=True,
    )
    model = PI0SingleStreamPytorch(cfg).to(device)
    model.eval()

    batch_size = 2
    z_vl = torch.randn(batch_size, cfg.z_vl_dim, device=device)
    state = torch.randn(batch_size, cfg.state_dim, device=device)
    actions = torch.randn(batch_size, cfg.action_horizon, cfg.action_dim, device=device)

    with torch.no_grad():
        loss = model(z_vl, state, actions)
        print("Forward loss shape:", loss.shape, "mean:", loss.mean().item())
        sampled_actions = model.sample_actions(device=device, z_vl=z_vl, state=state, noise=None, num_steps=5)
        print("Sampled actions shape:", sampled_actions.shape)


if __name__ == "__main__":
    _main()
