import torch

from direft import LowRankIntervention
from hard_concrete_direft import LowRankIntervention as HCLowRankIntervention

METHODS = ["frozen", "full_ft", "small_reft", "reft", "l0_reft"]


class ReftCfg:
    def __init__(self, args):
        self.args = args

        if args.method == "l0_reft":
            self.layers = None
            self.reft_class = HCLowRankIntervention
            self.new_layer = lambda: self.reft_class(
                hidden_dim=self.args.d,
                prefix_positions=[0, 1, 2, 3],
                suffix_positions=[-4, -3, -2, -1],
                rank=self.args.rank,
            )
        elif args.method == "small_reft":
            self.layers = None
            self.reft_class = LowRankIntervention
            self.new_layer = lambda: self.reft_class(
                hidden_dim=self.args.d,
                prefix_positions=[0],
                suffix_positions=[-1],
                rank=self.args.rank,
            )
        else:
            self.layers = None
            self.reft_class = LowRankIntervention
            self.new_layer = lambda: self.reft_class(
                hidden_dim=self.args.d,
                prefix_positions=[0, 1, 2, 3],
                suffix_positions=[-4, -3, -2, -1],
                rank=self.args.rank,
            )

    def fine_tune_reft_only(self, model):
        for p in model.parameters():
            p.requires_grad = False

        for m in model.modules():
            if isinstance(m, self.reft_class):
                for p in m.parameters():
                    p.requires_grad = True

    def l0_penalty_for_interventions(self, model, device):
        l0_penalty = torch.zeros((), device=device)
        n_gates = 0
        for m in model.modules():
            if isinstance(m, self.reft_class):
                l0_penalty = l0_penalty + m.l0_penalty()
                n_gates += m.n_gates()
        if n_gates > 0:
            l0_penalty = l0_penalty / n_gates
        return l0_penalty

    def gate_optimizer_groups(self, model, base_lr, gate_lr_mult):
        gate_params = []
        for m in model.modules():
            if isinstance(m, self.reft_class) and hasattr(m, "gate_param_groups"):
                gate_params.extend(m.gate_param_groups()["params"])
        gate_ids = {id(p) for p in gate_params}
        other_params = [
            p for p in model.parameters() if p.requires_grad and id(p) not in gate_ids
        ]
        return [
            {"params": other_params, "lr": base_lr},
            {"params": gate_params, "lr": base_lr * gate_lr_mult},
        ]
