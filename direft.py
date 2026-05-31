import math
import torch
import torch.nn as nn


class LowRankIntervention(nn.Module):
    def __init__(
        self,
        hidden_dim,
        prefix_positions,
        suffix_positions,
        rank=8,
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

        if self.n_suffixes > 0:
            self.suffix_W1 = nn.Parameter(
                torch.empty(self.n_suffixes, rank, hidden_dim)
            )
            self.suffix_b1 = nn.Parameter(torch.zeros(self.n_suffixes, rank))
            nn.init.kaiming_uniform_(self.suffix_W1, a=math.sqrt(5))

            self.suffix_W2 = nn.Parameter(
                torch.zeros(self.n_suffixes, hidden_dim, rank)
            )

    def _apply_absolute_positions(self, x):
        h = x[:, self.prefix_positions]

        bottleneck = torch.einsum(
            "btd,trd->btr", h, self.prefix_W1
        ) + self.prefix_b1.unsqueeze(0)
        update = torch.einsum("btr,tdr->btd", bottleneck, self.prefix_W2)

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

        x = x.clone()
        x[batch_idx, abs_pos] += update
        return x

    def forward(self, x, prompt_length):
        if self.n_prefixes != 0:
            x = self._apply_absolute_positions(x)
        if self.n_suffixes != 0:
            x = self._apply_suffix_relative_to_prompt(x, prompt_length)
        return x
