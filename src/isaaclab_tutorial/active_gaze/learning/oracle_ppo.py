# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO with RND and constant-weight Gaussian gaze supervision.

The update follows rsl_rl.algorithms.PPO at ea39cc2 (5.5.2 development, BSD-3-Clause). The native runner,
storage, GAE, optimizer, and checkpointing are retained. Chunk transitions add
executed-prefix likelihoods, per-control oracle targets, and final-state timeout
bootstrapping. The auxiliary targets never enter the actor.
"""

import math
from datetime import timedelta

import torch
from rsl_rl.algorithms import PPO
from torch import nn

from .chunks import chunk_gaussian_statistics
from .distributions import ClippedGaussianDistribution
from .rnd import ClippedInputRND


def gaze_loss(mean: torch.Tensor, std: torch.Tensor, labels: torch.Tensor, teacher_std=1e-4, count=None):
    """Unweighted mean-distance plus smooth-L1 standard-deviation loss.

    Labels contain two normalized gaze actions and a validity bit. Select valid
    rows before subtraction so an invalid, nonfinite target cannot poison grads.

    ``count`` is the number of valid labels to average over, when the rows are one part of a larger batch; left
    out, it is the rows' own.
    """
    valid = labels[:, 2] > 0.5
    residual = torch.where(valid[:, None], mean - torch.nan_to_num(labels[:, :2]), 0.0)
    std_error = nn.functional.smooth_l1_loss(std, torch.full_like(std, teacher_std), reduction="none").mean(dim=-1)
    count = valid.sum().clamp_min(1) if count is None else count
    return (residual.norm(dim=-1) + torch.where(valid, std_error, 0.0)).sum() / count


class OraclePPO(PPO):
    """Single-critic joint PPO for feedforward policies plus gaze-only distillation."""

    def __init__(
        self,
        actor,
        critic,
        storage,
        *,
        oracle_weight=1.0,
        oracle_std=1e-4,
        action_chunk_size=1,
        micro_batch_size=None,
        rnd_cfg=None,
        **kwargs,
    ):
        if micro_batch_size is not None and (type(micro_batch_size) is not int or micro_batch_size < 1):
            raise ValueError("micro_batch_size must be a positive integer or None.")
        if not math.isfinite(oracle_weight) or oracle_weight < 0:
            raise ValueError("oracle_weight must be finite and nonnegative.")
        if not math.isfinite(oracle_std) or oracle_std <= 0:
            raise ValueError("oracle_std must be finite and positive.")
        if actor.is_recurrent or critic.is_recurrent or kwargs.get("symmetry_cfg"):
            raise ValueError("This example supports feedforward PPO without symmetry.")
        if kwargs.get("schedule", "adaptive") != "fixed":
            raise ValueError("Use the native camera task's fixed learning-rate schedule.")
        super().__init__(actor, critic, storage, **kwargs)
        self.rnd = ClippedInputRND(device=self.device, **rnd_cfg) if rnd_cfg else None
        self.oracle_weight = float(oracle_weight)
        self.oracle_std = float(oracle_std)
        if type(action_chunk_size) is not int or action_chunk_size < 1:
            raise ValueError("Action chunk size must be positive.")
        self.action_chunk_size = action_chunk_size
        self.micro_batch_size = micro_batch_size
        self.clipped_actions = isinstance(self._raw_actor.distribution, ClippedGaussianDistribution)

    def act(self, obs):
        if self.action_chunk_size > 1 and (
            "chunk_valid" not in obs or obs["chunk_valid"].shape[-1] != self.action_chunk_size
        ):
            raise ValueError("Use ActionChunkWrapper with the configured action_chunk_size")
        with torch.autocast(torch.device(self.device).type, dtype=torch.bfloat16, enabled=self.use_mixed_precision):
            return super().act(obs)

    def broadcast_parameters(self):
        """Synchronize the models' state from rank 0, once every rank's renderer is ready."""
        # OVRTX initializes CUDA contexts on peer GPUs. Keep early ranks off
        # NCCL until every renderer is ready, so its GPU work cannot obstruct
        # another rank's remaining startup work. Cold shader builds can be slow.
        startup_group = torch.distributed.new_group(backend="gloo", timeout=timedelta(minutes=30))
        try:
            torch.distributed.monitored_barrier(group=startup_group, wait_all_ranks=True)
        finally:
            torch.distributed.destroy_process_group(startup_group)
        models = [self._raw_actor, self._raw_critic]
        if self.rnd is not None:
            models.append(self.rnd)
        for model in models:
            for value in model.state_dict().values():
                torch.distributed.broadcast(value, src=0)

    def process_env_step(self, obs, rewards, dones, extras):
        if self.rnd is not None:
            # Train on the same next-state stream that earns the novelty bonus.
            # These dedicated groups are not inputs to the actor or critic.
            self.transition.observations = self.transition.observations.clone(recurse=False)
            for key in self.rnd.obs_groups["rnd_state"]:
                self.transition.observations[key] = obs[key]
        bootstrap = None
        if "chunk_valid" in extras:
            transition = self.transition
            transition.observations = transition.observations.clone(recurse=False)
            for key in ("chunk_valid", "chunk_oracle"):
                transition.observations[key] = extras[key]
            transition.actions_log_prob, _ = chunk_gaussian_statistics(
                *transition.distribution_params,
                transition.actions,
                extras["chunk_valid"],
                clipped=self.clipped_actions,
            )
            with (
                torch.no_grad(),
                torch.autocast(
                    torch.device(self.device).type,
                    dtype=torch.bfloat16,
                    enabled=self.use_mixed_precision,
                ),
            ):
                final_values = self.critic(extras["chunk_timeout_observations"]).squeeze(-1)
            bootstrap = extras["chunk_timeout_discount"] * final_values.float()
            rewards = rewards + bootstrap
        step_dict = super().process_env_step(obs, rewards, dones, extras)
        if bootstrap is not None:
            # The logger sums these over each episode. Report the environment's rewards, without the value estimate
            # added for chunk timeouts.
            for key in ("Training/mean_reward", "Rnd/mean_extrinsic_reward"):
                if key in step_dict:
                    step_dict[key] = step_dict[key] - bootstrap
        return step_dict

    def gaze_labels(self, observations, size: int):
        """The teacher's gaze actions and their validity, one row per control step."""
        if "chunk_valid" in observations:
            return observations["chunk_oracle"].flatten(0, 1)
        labels = observations.get("oracle")
        if labels is None:
            if self.oracle_weight:
                raise ValueError("Gaze supervision requires oracle labels")
            labels = torch.zeros(size, 3, device=self.device)
        return labels

    def update(self):
        """Return mean losses and logger statistics, as the native PPO update does.

        A minibatch is one optimizer step. With ``micro_batch_size``, its gradient is accumulated over parts of at
        most that many samples, which bounds the update's memory without changing the step.
        """
        totals = torch.zeros(6, device=self.device)
        auxiliary_totals = {}
        updates = 0
        chunk = self.action_chunk_size
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            if self.normalize_advantage_per_mini_batch and batch.advantages.numel() > 1:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)
            size = len(batch.actions)
            labels = self.gaze_labels(batch.observations, size)
            valid = labels[:, 2] > 0.5
            terms = torch.zeros(4, device=self.device)
            self.optimizer.zero_grad()
            for start in range(0, size, self.micro_batch_size or size):
                rows = slice(start, min(start + (self.micro_batch_size or size), size))
                # Every loss but the gaze's is a mean over samples; the gaze's is a mean over valid labels.
                share = (rows.stop - rows.start) / size
                observations = batch.observations[rows]
                with torch.autocast(
                    torch.device(self.device).type,
                    enabled=self.use_mixed_precision,
                    dtype=torch.bfloat16,
                ):
                    self.actor(observations, stochastic_output=True)
                    if "chunk_valid" in observations:
                        log_prob, entropy = chunk_gaussian_statistics(
                            self.actor.output_mean,
                            self.actor.output_std,
                            batch.actions[rows],
                            observations["chunk_valid"],
                            clipped=self.clipped_actions,
                        )
                        entropy = entropy.mean()
                    else:
                        log_prob = self.actor.get_output_log_prob(batch.actions[rows])
                        entropy = self.actor.output_entropy.mean()
                    values = self.critic(observations).float()
                    ratio = torch.exp(log_prob - batch.old_actions_log_prob[rows].squeeze(-1))
                    advantages = batch.advantages[rows].squeeze(-1)
                    surrogate = torch.maximum(
                        -advantages * ratio,
                        -advantages * ratio.clamp(1 - self.clip_param, 1 + self.clip_param),
                    ).mean()
                    value_error = (values - batch.returns[rows]).square()
                    if self.use_clipped_value_loss:
                        old_values = batch.values[rows]
                        clipped = old_values + (values - old_values).clamp(-self.clip_param, self.clip_param)
                        value_error = torch.maximum(value_error, (clipped - batch.returns[rows]).square())
                    value_loss = value_error.mean()
                    gaze_actions = self.actor.output_mean.shape[-1] // chunk
                    oracle = gaze_loss(
                        self.actor.output_mean.reshape(-1, chunk, gaze_actions)[..., -2:].flatten(0, 1).float(),
                        self.actor.output_std.reshape(-1, chunk, gaze_actions)[..., -2:].flatten(0, 1).float(),
                        labels[rows.start * chunk : rows.stop * chunk],
                        self.oracle_std,
                        count=valid.sum().clamp_min(1),
                    )
                    auxiliary, metrics = self.auxiliary_loss(observations)
                    loss = (
                        share
                        * (surrogate + self.value_loss_coef * value_loss - self.entropy_coef * entropy + auxiliary)
                        + self.oracle_weight * oracle
                    )
                loss.backward()
                # Native PPO reports the entropy loss, the negated entropy.
                terms += torch.stack((share * value_loss, share * surrogate, -share * entropy, oracle)).detach()
                for name, value in metrics.items():
                    auxiliary_totals[name] = auxiliary_totals.get(name, 0) + share * value.detach()
            # Keep the small novelty networks in FP32, independently of actor AMP.
            rnd_loss = torch.zeros((), device=self.device)
            if self.rnd is not None:
                rnd_loss = self.rnd.compute_loss(batch.observations)
                self.rnd.optimizer.zero_grad()
                rnd_loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if self.rnd is not None:
                self.rnd.optimizer.step()
            totals += torch.cat((terms, torch.stack((valid.float().mean(), rnd_loss.detach()))))
            updates += 1
        obs = self.storage.observations.flatten(0, 1)
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        if self.rnd is not None:
            self.rnd.update_normalization(obs)
        self.storage.clear()
        loss_dict = dict(
            zip(
                ("value", "surrogate", "entropy", "oracle", "oracle_valid", "rnd"),
                (totals / updates).tolist(),
                strict=True,
            )
        )
        loss_dict.update({key: (value / updates).item() for key, value in auxiliary_totals.items()})
        stats_dict = {
            "Optimizer/learning_rate": self.learning_rate,
            "Model/mean_policy_std": self.actor.output_std.mean().item(),
        }
        if self.rnd is not None:
            stats_dict["Rnd/rnd_weight"] = self.rnd.weight
        return loss_dict, stats_dict

    def auxiliary_loss(self, observations):
        """Optional task-supervised loss on the shared actor forward pass."""
        return torch.zeros((), device=self.device), {}
