from torch import nn

import torch.nn.functional as F

from modules.attention import CausalSelfAttention


class GPT2Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Multi-head attention.
        self.self_attention = CausalSelfAttention(config)
        # Add-norm for multi-head attention.
        self.attention_dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.attention_layer_norm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.attention_dropout = nn.Dropout(config.hidden_dropout_prob)
        # Feed forward.
        self.interm_dense = nn.Linear(config.hidden_size, config.intermediate_size)
        self.interm_af = F.gelu
        # Add-norm for feed forward.
        self.out_dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.out_layer_norm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.out_dropout = nn.Dropout(config.hidden_dropout_prob)

        self.reft_module = None

    def add(self, input, output, dense_layer, dropout):
        """
        - This function is applied after the multi-head attention layer as well as after the feed forward layer.
        - GPT-2 layer applies dropout to the transformed output of each sub-layer,
          before it is added to the sub-layer input. WE DO NOT APPLY THE LAYER NORM
          IN THIS FUNCTION.
        """
        return input + dropout(dense_layer(output))

    def forward(self, hidden_states, attention_mask, prompt_length):
        """
        - A multi-head attention layer (CausalSelfAttention) that computes self-attention based on masked inputs.
        - Layer normalization applied *before* the attention layer and feed-forward layer.
        - Apply dropout, residual connection, and layer normalization according to the plot in the assignment. (Use self.add)
        - A feed-forward layer that applies transformations to further refine the hidden states.
        """
        residual = hidden_states
        x = self.attention_layer_norm(hidden_states)
        x = self.self_attention(x, attention_mask)
        hidden_states2 = self.add(
            residual, x, self.attention_dense, self.attention_dropout
        )

        residual = hidden_states2
        x = self.out_layer_norm(hidden_states2)
        x = self.interm_dense(x)
        x = self.interm_af(x)

        out = self.add(residual, x, self.out_dense, self.out_dropout)
        if self.reft_module is not None:
            out = self.reft_module(out, prompt_length)

        return out
