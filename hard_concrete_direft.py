import math
import torch
import torch.nn as nn

HARD_CONCRETE_TEMPERATURE = 2 / 3
HARD_CONCRETE_STRETCH_LOW = -0.1
HARD_CONCRETE_STRETCH_HIGH = 1.1
HARD_CONCRETE_INIT_LOG_ALPHA = 0.5


# Louizos et al., 2018.
class HardConcreteGates(nn.Module):
    def __init__(
        self,
        n_gates,
        temperature,
        stretch_low,
        stretch_high,
        init_log_alpha,
    ):
        super().__init__()
        self.temperature = temperature
        self.stretch_low = stretch_low
        self.stretch_high = stretch_high

        self.log_alpha = nn.Parameter(torch.full((n_gates,), init_log_alpha))

    def forward(self):
        if self.training:
            u = torch.rand_like(self.log_alpha).clamp(1e-8, 1.0 - 1e-8)
            s = torch.sigmoid((torch.logit(u) + self.log_alpha) / self.temperature)
        else:
            s = torch.sigmoid(self.log_alpha)
        s_bar = s * (self.stretch_high - self.stretch_low) + self.stretch_low
        return s_bar.clamp(0.0, 1.0)

    def l0_penalty(self):
        return torch.sigmoid(
            self.log_alpha
            - self.temperature * math.log(-self.stretch_low / self.stretch_high)
        ).sum()


# DiReFT + L0 Gates
class LowRankIntervention(nn.Module):
    def __init__(
        self,
        hidden_dim,
        prefix_positions,
        suffix_positions,
        rank=8,
        gate_temperature=HARD_CONCRETE_TEMPERATURE,
        gate_stretch_low=HARD_CONCRETE_STRETCH_LOW,
        gate_stretch_high=HARD_CONCRETE_STRETCH_HIGH,
        gate_init_log_alpha=HARD_CONCRETE_INIT_LOG_ALPHA,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rank = rank

        prefix_positions = torch.as_tensor(prefix_positions, dtype=torch.long).flatten()
        self.n_prefixes = prefix_positions.numel()
        self.register_buffer("prefix_positions", prefix_positions, persistent=False)

        suffix_positions = torch.as_tensor(suffix_positions, dtype=torch.long).flatten()
        self.n_suffixes = suffix_positions.numel()
        self.register_buffer("suffix_positions", suffix_positions, persistent=False)

        if self.n_prefixes > 0:
            self.prefix_W1 = nn.Parameter(
                torch.empty(self.n_prefixes, rank, hidden_dim)
            )
            self.prefix_b1 = nn.Parameter(torch.zeros(self.n_prefixes, rank))
            nn.init.kaiming_uniform_(self.prefix_W1, a=math.sqrt(5))

            self.prefix_W2 = nn.Parameter(
                torch.zeros(self.n_prefixes, hidden_dim, rank)
            )

            self.prefix_gates = HardConcreteGates(
                n_gates=self.n_prefixes,
                temperature=gate_temperature,
                stretch_low=gate_stretch_low,
                stretch_high=gate_stretch_high,
                init_log_alpha=gate_init_log_alpha,
            )

        if self.n_suffixes > 0:
            self.suffix_W1 = nn.Parameter(
                torch.empty(self.n_suffixes, rank, hidden_dim)
            )
            self.suffix_b1 = nn.Parameter(torch.zeros(self.n_suffixes, rank))
            nn.init.kaiming_uniform_(self.suffix_W1, a=math.sqrt(5))

            self.suffix_W2 = nn.Parameter(
                torch.zeros(self.n_suffixes, hidden_dim, rank)
            )

            self.suffix_gates = HardConcreteGates(
                n_gates=self.n_suffixes,
                temperature=gate_temperature,
                stretch_low=gate_stretch_low,
                stretch_high=gate_stretch_high,
                init_log_alpha=gate_init_log_alpha,
            )

    @property
    def has_prefix(self):
        return self.n_prefixes > 0

    @property
    def has_suffix(self):
        return self.n_suffixes > 0

    def l0_penalty(self):
        penalty = torch.tensor(0.0, device=self.prefix_positions.device)
        if self.has_prefix:
            penalty = penalty + self.prefix_gates.l0_penalty()
        if self.has_suffix:
            penalty = penalty + self.suffix_gates.l0_penalty()
        return penalty

    def n_gates(self):
        n = 0
        if self.has_prefix:
            n += self.prefix_gates.log_alpha.numel()
        if self.has_suffix:
            n += self.suffix_gates.log_alpha.numel()
        return n

    def gate_param_groups(self, lr=None):
        params = []
        if self.has_prefix:
            params.extend(self.prefix_gates.parameters())
        if self.has_suffix:
            params.extend(self.suffix_gates.parameters())
        group = {"params": params}
        if lr is not None:
            group["lr"] = lr
        return group

    def _apply_absolute_positions(self, x):
        h = x[:, self.prefix_positions]

        bottleneck = torch.einsum(
            "btd,trd->btr", h, self.prefix_W1
        ) + self.prefix_b1.unsqueeze(0)
        update = torch.einsum("btr,tdr->btd", bottleneck, self.prefix_W2)

        gates = self.prefix_gates().unsqueeze(0).unsqueeze(-1)
        update = update * gates

        x = x.clone()
        x[:, self.prefix_positions] += update
        return x

    def _apply_suffix_relative_to_prompt(self, x, prompt_length):
        B, T, D = x.shape
        prompt_length = prompt_length.to(device=x.device, dtype=torch.long).view(B)

        abs_pos = prompt_length.unsqueeze(-1) + self.suffix_positions.unsqueeze(0)

        batch_idx = torch.arange(B, device=x.device).unsqueeze(-1)
        h = x[batch_idx, abs_pos]

        bottleneck = torch.einsum(
            "btd,trd->btr", h, self.suffix_W1
        ) + self.suffix_b1.unsqueeze(0)
        update = torch.einsum("btr,tdr->btd", bottleneck, self.suffix_W2)

        gates = self.suffix_gates().unsqueeze(0).unsqueeze(-1)
        update = update * gates

        x = x.clone()
        x[batch_idx, abs_pos] += update
        return x

    def forward(self, x, prompt_length):
        if self.has_prefix:
            x = self._apply_absolute_positions(x)
        if self.has_suffix:
            x = self._apply_suffix_relative_to_prompt(x, prompt_length)
        return x
