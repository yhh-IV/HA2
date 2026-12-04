"""HA2 actor-critic: shared graph encoder, IAR advisory decoder, value head and
hierarchical adversary.

Input graph (PyG Data / Batch):
    x                [M, node_dim]   normalized velocity
    edge_index       [2, E]          conflict edges
    edge_attr        [E, edge_dim]   conflict type, spatial margin, temporal margin
    controlled_mask  [M], optional   nodes that receive guidance (default: all)
    batch            [M], optional

Per-agent outputs follow the order of the controlled nodes in the batch.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv, global_mean_pool

from .config import HA2Config

NEG_INF = -1.0e9


def _mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, out_dim))


class PolicyOutput(NamedTuple):
    actions: torch.Tensor  # [Nc]
    log_probs: torch.Tensor  # [Nc] log pi(a_i | a_<i, s), node + action term for IAR
    values: torch.Tensor  # [Nc] V_i(s)
    joint_log_prob: torch.Tensor  # [B]
    node_entropy: torch.Tensor  # [B]
    action_entropy: torch.Tensor  # [B]
    decode_order: torch.Tensor  # [Nc] node indices in decoding order


class AdversaryOutput(NamedTuple):
    z_delay: torch.Tensor  # Gaussian latents, kept for the PPO update
    z_noise: torch.Tensor
    delay: torch.Tensor  # [s]
    noise: torch.Tensor  # [km/h]
    log_probs: torch.Tensor
    entropy: torch.Tensor


class HA2ActorCritic(nn.Module):
    def __init__(self, cfg: HA2Config):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_dim
        A = cfg.num_actions

        # shared encoder
        self.node_proj = nn.Linear(cfg.node_dim, H)
        self.edge_encoders = nn.ModuleList([nn.Linear(cfg.edge_dim, H) for _ in range(cfg.num_blocks)])
        self.gnn_layers = nn.ModuleList(
            [GINEConv(nn=_mlp(H, H, H), train_eps=True) for _ in range(cfg.num_blocks)]
        )

        # advisory decoder, input [h_i, g, c]
        decoder_in = 3 * H
        self.sel_head = _mlp(decoder_in, H, 1)
        self.act_head = _mlp(decoder_in, H, A)
        self.action_emb = nn.Embedding(A, H)
        self.commit_gru = nn.GRUCell(2 * H, H)
        self.val_head = _mlp(2 * H, H, 1)

        # adversary, input [h_i, g, emb(a_i)]
        if cfg.use_adversary:
            self.adv_action_emb = nn.Embedding(A, cfg.adv_action_emb_dim)
            adv_in = 2 * H + cfg.adv_action_emb_dim
            if cfg.adversary == "hierarchical":
                self.adv_delay_head = _mlp(adv_in, H, 1)
                self.adv_delay_emb = nn.Sequential(nn.Linear(1, cfg.adv_delay_emb_dim), nn.ReLU())
                self.adv_noise_head = _mlp(adv_in + cfg.adv_delay_emb_dim, H, 1)
                nn.init.constant_(self.adv_delay_head[-1].bias, cfg.adv_delay_mean_bias_init)
                nn.init.constant_(self.adv_noise_head[-1].bias, 0.0)
            elif cfg.adversary == "independent":
                self.adv_delay_head = _mlp(adv_in, H, 1)
                self.adv_noise_head = _mlp(adv_in, H, 1)
                nn.init.constant_(self.adv_delay_head[-1].bias, cfg.adv_delay_mean_bias_init)
                nn.init.constant_(self.adv_noise_head[-1].bias, 0.0)
            elif cfg.adversary == "flat_joint":
                self.adv_joint_head = _mlp(adv_in, H, 2)
                with torch.no_grad():
                    self.adv_joint_head[-1].bias.copy_(torch.tensor([cfg.adv_delay_mean_bias_init, 0.0]))
            else:
                raise ValueError(f"unknown adversary type: {cfg.adversary}")
            init = float(min(max(cfg.adv_logstd_init, cfg.adv_logstd_min + 0.25), cfg.adv_logstd_max - 0.25))
            self.adv_delay_logstd = nn.Parameter(torch.full((1,), init))
            self.adv_noise_logstd = nn.Parameter(torch.full((1,), init))

    def adversary_parameters(self):
        return [p for n, p in self.named_parameters() if "adv" in n.lower()]

    def advisory_parameters(self):
        return [p for n, p in self.named_parameters() if "adv" not in n.lower()]

    def encode(self, data: Data) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(data.x.shape[0], dtype=torch.long, device=data.x.device)
        num_graphs = getattr(data, "num_graphs", None)
        if num_graphs is None:
            num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        num_graphs = int(num_graphs)
        if data.x.shape[0] == 0:
            h = data.x.new_zeros((0, self.cfg.hidden_dim))
            return h, data.x.new_zeros((num_graphs, self.cfg.hidden_dim)), batch

        x = F.relu(self.node_proj(data.x))
        has_edges = data.edge_index.numel() > 0
        for layer, edge_encoder in zip(self.gnn_layers, self.edge_encoders):
            edge_emb = edge_encoder(data.edge_attr) if has_edges else x.new_zeros((0, self.cfg.hidden_dim))
            x = F.relu(layer(x, data.edge_index, edge_emb) + x)
            x = F.dropout(x, p=self.cfg.dropout, training=self.training)

        g = global_mean_pool(x, batch, size=num_graphs)
        return x, g, batch

    @staticmethod
    def _controlled_nodes(data: Data, num_nodes: int, device: torch.device) -> torch.Tensor:
        mask = getattr(data, "controlled_mask", None)
        if mask is None:
            return torch.arange(num_nodes, device=device)
        return torch.nonzero(mask.to(device=device, dtype=torch.bool).reshape(num_nodes), as_tuple=False).flatten()

    def forward(
        self,
        data: Data,
        action_mask: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> PolicyOutput:
        return self._policy(data, action_mask, deterministic, forced_actions=None, forced_order=None)

    act = forward

    def evaluate_actions(
        self,
        data: Data,
        actions: torch.Tensor,
        decode_order: torch.Tensor | None,
        action_mask: torch.Tensor | None = None,
    ) -> PolicyOutput:
        return self._policy(data, action_mask, False, forced_actions=actions, forced_order=decode_order)

    def _policy(self, data, action_mask, deterministic, forced_actions, forced_order) -> PolicyOutput:
        h, g, batch = self.encode(data)
        device, dtype = h.device, h.dtype
        num_nodes, num_graphs = h.shape[0], g.shape[0]
        nodes = self._controlled_nodes(data, num_nodes, device)
        n_ctrl = nodes.numel()

        values = self.val_head(torch.cat([h[nodes], g[batch[nodes]]], dim=-1)).squeeze(-1)
        out = dict(
            actions=torch.zeros(n_ctrl, dtype=torch.long, device=device),
            log_probs=torch.zeros(n_ctrl, dtype=dtype, device=device),
            joint_log_prob=torch.zeros(num_graphs, dtype=dtype, device=device),
            node_entropy=torch.zeros(num_graphs, dtype=dtype, device=device),
            action_entropy=torch.zeros(num_graphs, dtype=dtype, device=device),
        )
        if n_ctrl == 0:
            return PolicyOutput(values=values, decode_order=nodes, **out)

        if action_mask is None:
            action_mask = torch.ones(num_nodes, self.cfg.num_actions, dtype=torch.bool, device=device)
        action_mask = action_mask.to(device=device, dtype=torch.bool)
        if forced_actions is not None:
            forced_actions = forced_actions.to(device=device, dtype=torch.long).reshape(-1)
            if forced_actions.numel() != n_ctrl:
                raise ValueError(f"expected {n_ctrl} actions, got {forced_actions.numel()}")

        if self.cfg.decoder == "oneshot":
            order = self._decode_oneshot(h, g, batch, nodes, action_mask, deterministic, forced_actions, out)
        else:
            order = self._decode_iar(h, g, batch, nodes, action_mask, deterministic, forced_actions, forced_order, out)
        return PolicyOutput(values=values, decode_order=order, **out)

    def _masked_logits(self, logits: torch.Tensor, feasible: torch.Tensor) -> torch.Tensor:
        feasible = feasible.clone()
        empty = ~feasible.any(dim=-1, keepdim=True)
        feasible = feasible | empty  # no feasible action: allow all
        return logits.masked_fill(~feasible, NEG_INF)

    def _decode_oneshot(self, h, g, batch, nodes, action_mask, deterministic, forced_actions, out):
        graph_idx = batch[nodes]
        c0 = h.new_zeros((nodes.numel(), self.cfg.hidden_dim))
        logits = self._masked_logits(self.act_head(torch.cat([h[nodes], g[graph_idx], c0], dim=-1)), action_mask[nodes])
        dist = Categorical(logits=logits)
        if forced_actions is not None:
            actions = forced_actions
        elif deterministic:
            actions = logits.argmax(dim=-1)
        else:
            actions = dist.sample()
        lp = dist.log_prob(actions)
        out["actions"] = actions
        out["log_probs"] = lp
        out["joint_log_prob"].index_add_(0, graph_idx, lp)
        out["action_entropy"].index_add_(0, graph_idx, dist.entropy())
        return nodes

    def _decode_iar(self, h, g, batch, nodes, action_mask, deterministic, forced_actions, forced_order, out):
        device = h.device
        pos_of_node = torch.full((h.shape[0],), -1, dtype=torch.long, device=device)
        pos_of_node[nodes] = torch.arange(nodes.numel(), device=device)
        graph_of_ctrl = batch[nodes]
        if forced_order is not None:
            forced_order = forced_order.to(device=device, dtype=torch.long)

        orders = []
        for b in range(g.shape[0]):
            cand = nodes[graph_of_ctrl == b]
            if cand.numel() == 0:
                continue
            forced_b = forced_order[batch[forced_order] == b] if forced_order is not None else None
            if forced_b is not None and forced_b.numel() != cand.numel():
                raise ValueError("decode_order must contain each controlled node exactly once per graph")

            c = h.new_zeros(self.cfg.hidden_dim)
            g_b = g[b]
            selected = torch.zeros(cand.numel(), dtype=torch.bool, device=device)
            order_b = []
            for step in range(cand.numel()):
                # select the next agent
                r = cand.numel()
                sel_in = torch.cat([h[cand], g_b.expand(r, -1), c.expand(r, -1)], dim=-1)
                sel_logits = self.sel_head(sel_in).squeeze(-1).masked_fill(selected, NEG_INF)
                sel_dist = Categorical(logits=sel_logits)
                if forced_b is not None:
                    match = torch.nonzero(cand == forced_b[step], as_tuple=False).flatten()
                    if match.numel() != 1 or bool(selected[match[0]]):
                        raise ValueError("invalid decode_order")
                    k = match[0]
                elif deterministic:
                    k = sel_logits.argmax()
                else:
                    k = sel_dist.sample()
                node = cand[k]

                # guidance for the selected agent
                act_logits = self._masked_logits(
                    self.act_head(torch.cat([h[node], g_b, c], dim=-1)), action_mask[node]
                )
                act_dist = Categorical(logits=act_logits)
                pos = pos_of_node[node]
                if forced_actions is not None:
                    a = forced_actions[pos]
                elif deterministic:
                    a = act_logits.argmax()
                else:
                    a = act_dist.sample()

                step_lp = sel_dist.log_prob(k) + act_dist.log_prob(a)
                out["actions"][pos] = a
                out["log_probs"][pos] = step_lp
                out["joint_log_prob"][b] = out["joint_log_prob"][b] + step_lp
                out["node_entropy"][b] = out["node_entropy"][b] + sel_dist.entropy()
                out["action_entropy"][b] = out["action_entropy"][b] + act_dist.entropy()

                # update decoding history
                gru_in = torch.cat([h[node], self.action_emb(a.reshape(()))], dim=-1)
                c = self.commit_gru(gru_in.unsqueeze(0), c.unsqueeze(0)).squeeze(0)
                selected = selected.clone()
                selected[k] = True
                order_b.append(node.reshape(1))
            orders.append(torch.cat(order_b))
        return torch.cat(orders) if orders else nodes.new_empty((0,))

    @torch.no_grad()
    def predict(self, data: Data, deterministic: bool = True):
        was_training = self.training
        self.eval()
        out = self.forward(data.to(next(self.parameters()).device), deterministic=deterministic)
        self.train(was_training)
        return out.actions.cpu()

    def _adv_input(self, data: Data, actions: torch.Tensor):
        # encoder features are detached, the adversary does not update the encoder
        h, g, batch = self.encode(data)
        nodes = self._controlled_nodes(data, h.shape[0], h.device)
        actions = actions.to(device=h.device, dtype=torch.long).reshape(-1)
        if actions.numel() != nodes.numel():
            raise ValueError(f"expected {nodes.numel()} guided actions, got {actions.numel()}")
        a_emb = self.adv_action_emb(actions.detach())
        return torch.cat([h[nodes].detach(), g[batch[nodes]].detach(), a_emb], dim=-1)

    def _std(self, logstd: torch.Tensor) -> torch.Tensor:
        return logstd.clamp(self.cfg.adv_logstd_min, self.cfg.adv_logstd_max).exp()

    def _delay_dist(self, hin: torch.Tensor) -> Normal:
        mean = self.adv_joint_head(hin)[:, 0] if self.cfg.adversary == "flat_joint" else self.adv_delay_head(hin).squeeze(-1)
        return Normal(mean, self._std(self.adv_delay_logstd).expand_as(mean))

    def _noise_dist(self, hin: torch.Tensor, z_delay: torch.Tensor) -> Normal:
        if self.cfg.adversary == "flat_joint":
            mean = self.adv_joint_head(hin)[:, 1]
        elif self.cfg.adversary == "hierarchical":
            delay_feat = torch.sigmoid(z_delay.detach()).unsqueeze(-1)
            mean = self.adv_noise_head(torch.cat([hin, self.adv_delay_emb(delay_feat)], dim=-1)).squeeze(-1)
        else:
            mean = self.adv_noise_head(hin).squeeze(-1)
        return Normal(mean, self._std(self.adv_noise_logstd).expand_as(mean))

    def adversary(self, data: Data, actions: torch.Tensor, deterministic: bool = False) -> AdversaryOutput:
        if not self.cfg.use_adversary:
            raise RuntimeError("model was built with use_adversary=False")
        hin = self._adv_input(data, actions)
        delay_dist = self._delay_dist(hin)
        z_delay = delay_dist.mean if deterministic else delay_dist.sample()
        noise_dist = self._noise_dist(hin, z_delay)
        z_noise = noise_dist.mean if deterministic else noise_dist.sample()
        return AdversaryOutput(
            z_delay=z_delay,
            z_noise=z_noise,
            delay=self.cfg.delay_max * torch.sigmoid(z_delay),
            noise=self.cfg.noise_max * torch.tanh(z_noise),
            log_probs=delay_dist.log_prob(z_delay) + noise_dist.log_prob(z_noise),
            entropy=delay_dist.entropy() + noise_dist.entropy(),
        )

    def evaluate_adversary(
        self,
        data: Data,
        actions: torch.Tensor,
        z_delay: torch.Tensor,
        z_noise: torch.Tensor,
    ) -> AdversaryOutput:
        hin = self._adv_input(data, actions)
        z_delay = z_delay.to(hin).reshape(-1)
        z_noise = z_noise.to(hin).reshape(-1)
        delay_dist = self._delay_dist(hin)
        noise_dist = self._noise_dist(hin, z_delay)
        return AdversaryOutput(
            z_delay=z_delay,
            z_noise=z_noise,
            delay=self.cfg.delay_max * torch.sigmoid(z_delay),
            noise=self.cfg.noise_max * torch.tanh(z_noise),
            log_probs=delay_dist.log_prob(z_delay) + noise_dist.log_prob(z_noise),
            entropy=delay_dist.entropy() + noise_dist.entropy(),
        )
