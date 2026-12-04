# HA2

Network model for the paper "Robust Advisory Autonomy for Traffic Optimization via Hierarchical
Adversarial Reinforcement Learning".

This repository contains the network only (graph encoder, inter-agent autoregressive advisory
decoder, value head and hierarchical adversary). Simulators, environment wrappers and training
scripts are not included.

## Simulators

The experiments use two open-source simulators. Please refer to their repositories for
installation and scenario setup.

- Airport surface operations (Changi Airport): OpenTaxi, https://github.com/ATMRI-NTU/OpenTaxi
- Roadway traffic (roundabout): Highway-env, https://github.com/Farama-Foundation/HighwayEnv
  (documentation: https://highway-env.farama.org/)

Use the `AIRPORT_SURFACE` preset with OpenTaxi and `ROADWAY` with Highway-env.

## Files

```
ha2/config.py    model configuration and the two presets (Table 1)
ha2/network.py   HA2ActorCritic
```

Requirements: `torch`, `torch_geometric`.

## Model

- Encoder: node and edge encoders, L GINEConv blocks, mean pooling for the global feature g.
- Advisory decoder (IAR): at each step the selection head (`sel_head`) picks the next agent from
  [h_i, g, c], the action head (`act_head`) gives its guidance, and a GRU (`commit_gru`) updates
  the decoding history c.
- Value head: per-agent V_i(s) from [h_i, g].
- Adversary: uses detached encoder features and the guided action. The delay head samples
  z_delay, and the noise head is also conditioned on an embedding of the sampled delay.
  delay = delay_max * sigmoid(z_delay), noise = noise_max * tanh(z_noise).
- Ablations: `decoder="oneshot"` (w/o IAR), `adversary="flat_joint"` or `"independent"`.

Adversary parameters all have `adv` in their names; `advisory_parameters()` and
`adversary_parameters()` return the two parameter groups.

## Usage

```python
from ha2 import HA2ActorCritic, AIRPORT_SURFACE

model = HA2ActorCritic(AIRPORT_SURFACE)
pol = model(graph_batch)
atk = model.adversary(graph_batch, pol.actions)  # delay [s], noise [km/h]

# PPO update
pol_new = model.evaluate_actions(graph_batch, pol.actions, pol.decode_order)
atk_new = model.evaluate_adversary(graph_batch, pol.actions, atk.z_delay, atk.z_noise)
```

## References

- Ali, H.; Yang, H.; Pham, D.-T.; and Alam, S. 2025. OpenTaxi: Open-Source Modular Simulator for
  Airport Surface Operations. https://github.com/ATMRI-NTU/OpenTaxi
- Leurent, E. 2018. An Environment for Autonomous Driving Decision-Making.
  https://github.com/Farama-Foundation/HighwayEnv
