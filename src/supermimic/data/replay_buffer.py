"""GPU ring replay buffer laid out as [env, time].

Each row holds the state ``s_t`` at the start of a control step together with the
transition that followed it: clean action ``a_t``, executed action ``a_exec_t``, sim
context ``xi_t``, reward ``r_{t+1}``, the target frame/clip of that step and bookkeeping
flags. When an episode ends an extra *terminal* row is written that holds ``s_{T+1}``
(no transition out of it) and the termination label of that state, so k-step windows
can use it as their last target state and the termination head gets positive labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class WindowBatch:
    states: torch.Tensor  # (k+1, n, S)
    a_exec: torch.Tensor  # (k, n, A)
    a_clean: torch.Tensor  # (k, n, A)
    xi: torch.Tensor  # (n, X) context at the window start (constant inside an episode)
    reward: torch.Tensor  # (k, n)
    done: torch.Tensor  # (k, n) termination label of states 1..k
    frame: torch.Tensor  # (k, n) target frame of each transition


@dataclass
class StartBatch:
    state: torch.Tensor  # (n, S)
    xi: torch.Tensor  # (n, X)
    frame: torch.Tensor  # (n,) current target frame
    prev_action: torch.Tensor  # (n, A) clean action of the previous step (0 at episode start)
    hist_states: torch.Tensor  # (hist, n, S) states s_{t-hist+1..t} (backfilled at episode start)
    hist_actions: (
        torch.Tensor
    )  # (hist, n, A) clean actions a_{t-hist..t-1} aligned with hist_states' obs


class ReplayBuffer:
    def __init__(
        self, num_envs: int, capacity: int, state_dim: int, act_dim: int, xi_dim: int, device
    ):
        self.E, self.T = num_envs, capacity
        self.device = torch.device(device)
        E, T = num_envs, capacity
        f = lambda *shape: torch.zeros(E, T, *shape, device=self.device)  # noqa: E731
        self.s = f(state_dim)
        self.a = f(act_dim)
        self.a_exec = f(act_dim)
        self.xi = f(xi_dim)
        self.r = f()
        self.done = f()
        self.frame = torch.zeros(E, T, dtype=torch.long, device=self.device)
        self.clip = torch.zeros(E, T, dtype=torch.long, device=self.device)
        self.ep_id = torch.full((E, T), -1, dtype=torch.long, device=self.device)
        self.terminal = torch.zeros(E, T, dtype=torch.bool, device=self.device)
        self.ep_start = torch.zeros(E, T, dtype=torch.bool, device=self.device)
        self.valid = torch.zeros(E, T, dtype=torch.bool, device=self.device)
        self.ptr = torch.zeros(E, dtype=torch.long, device=self.device)
        self.ep_counter = torch.zeros(E, dtype=torch.long, device=self.device)
        self.total_rows = 0
        self._time_indices = torch.arange(T, device=self.device)[None, :]

    # ------------------------------------------------------------------ writes

    @torch.no_grad()
    def add(self, env_ids, s, a, a_exec, xi, r, done, frame, clip, terminal, ep_start) -> None:
        p = self.ptr[env_ids]
        self.s[env_ids, p] = s
        self.a[env_ids, p] = a
        self.a_exec[env_ids, p] = a_exec
        self.xi[env_ids, p] = xi
        self.r[env_ids, p] = r
        self.done[env_ids, p] = done
        self.frame[env_ids, p] = frame
        self.clip[env_ids, p] = clip
        self.ep_id[env_ids, p] = self.ep_counter[env_ids]
        self.terminal[env_ids, p] = terminal
        self.ep_start[env_ids, p] = ep_start
        self.valid[env_ids, p] = True
        self.ptr[env_ids] = (p + 1) % self.T
        self.total_rows += int(env_ids.numel())

    @torch.no_grad()
    def end_episode(self, env_ids) -> None:
        self.ep_counter[env_ids] += 1

    @property
    def size(self) -> int:
        return int(self.valid.sum().item())

    # ------------------------------------------------------------------ sampling helpers

    @torch.no_grad()
    def window_mask(self, k: int) -> torch.Tensor:
        """(E,T) True where rows t..t+k are valid, same episode, and t..t+k-1 are non-terminal."""
        if k >= self.T:
            return torch.zeros_like(self.valid)
        ok = self.valid & ~self.terminal
        if k <= 0:
            return ok
        # Combine overlapping spans of valid adjacent transitions. A terminal
        # row can be the target of the last transition in a window.
        ok &= torch.roll(self.valid, shifts=-1, dims=1)
        ok &= self.ep_id == torch.roll(self.ep_id, shifts=-1, dims=1)
        span = 1
        while span < k:
            extra = min(span, k - span)
            ok &= torch.roll(ok, shifts=-extra, dims=1)
            span += extra
        # Cut windows across the write pointer even inside a single episode.
        dist_to_ptr = (self.ptr[:, None] - 1) - self._time_indices
        dist_to_ptr.remainder_(self.T)
        ok &= dist_to_ptr >= k
        return ok

    @torch.no_grad()
    def _sample_from_mask(self, mask: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        flat = mask.reshape(-1)
        total = int(flat.sum().item())
        if total == 0:
            raise RuntimeError("replay buffer has no sampleable rows yet")
        idx = torch.multinomial(flat.float(), n, replacement=True)
        return idx // self.T, idx % self.T

    @torch.no_grad()
    def sample_windows(
        self, n: int, k: int, *, mask: torch.Tensor | None = None
    ) -> WindowBatch:
        """Reuse a mask for k while the replay rows and write pointers stay fixed."""
        if mask is None:
            mask = self.window_mask(k)
        e, t = self._sample_from_mask(mask, n)
        return self._window_batch(e, t, k)

    @torch.no_grad()
    def sample_indexed_windows(self, n: int, k: int, starts: torch.Tensor) -> WindowBatch:
        """Sample uniformly from precomputed flat starts for the current replay rows."""
        count = starts.numel()
        if count == 0:
            raise RuntimeError("replay buffer has no sampleable rows yet")
        chosen = starts[torch.randint(count, (n,), device=starts.device)]
        return self._window_batch(chosen // self.T, chosen % self.T, k)

    def _window_batch(self, e: torch.Tensor, t: torch.Tensor, k: int) -> WindowBatch:
        offs = torch.arange(k + 1, device=self.device)
        tt = (t[None, :] + offs[:, None]) % self.T  # (k+1, n)
        ee = e[None, :].expand_as(tt)
        return WindowBatch(
            states=self.s[ee, tt],
            a_exec=self.a_exec[ee[:-1], tt[:-1]],
            a_clean=self.a[ee[:-1], tt[:-1]],
            xi=self.xi[e, t],
            reward=self.r[ee[:-1], tt[:-1]],
            # Each transition row stores done(s_{t+1}), supplied by the
            # recorder after executing a_t. Reading row t+1 would label the
            # preceding state terminal one step too early near episode ends.
            done=self.done[ee[:-1], tt[:-1]],
            frame=self.frame[ee[:-1], tt[:-1]],
        )

    @torch.no_grad()
    def sample_starts(self, n: int, hist: int, reset_start_fraction: float = 0.0) -> StartBatch:
        if not 0 <= reset_start_fraction <= 1:
            raise ValueError("Reset start fraction must be within [0, 1]")
        mask = self.valid & ~self.terminal
        # Exclude starts whose history reaches the write pointer. Release
        # the full-buffer distance before drawing from the mask.
        mask &= ((self.ptr[:, None] - 1) - self._time_indices).remainder_(self.T) < (
            self.T - hist - 1
        )
        reset_count = int(n * reset_start_fraction)
        reset_mask = mask & self.ep_start if reset_count else None
        if reset_mask is not None and reset_mask.any():
            e, t = self._sample_from_mask(reset_mask, reset_count)
            if reset_count < n:
                rest_e, rest_t = self._sample_from_mask(mask, n - reset_count)
                e, t = torch.cat([e, rest_e]), torch.cat([t, rest_t])
        else:
            e, t = self._sample_from_mask(mask, n)
        offs = torch.arange(hist, device=self.device) - (hist - 1)  # -(hist-1) .. 0
        tt = (t[None, :] + offs[:, None]) % self.T  # (hist, n)
        ee = e[None, :].expand(hist, n)
        episode = self.ep_id[e, t][None, :]
        same_ep = (self.ep_id[ee, tt] == episode) & self.valid[ee, tt]
        # Backfill: for rows outside the episode, use the first in-episode row of the window.
        first_ok = same_ep.float().argmax(
            dim=0
        )  # first True index per column (same_ep[-1] is always True)
        tt_fixed = torch.where(
            same_ep, tt, tt[first_ok, torch.arange(n, device=self.device)][None, :].expand(hist, n)
        )
        hist_states = self.s[ee, tt_fixed]
        # Actions preceding each history state: a at row-1 if same episode else 0.
        tprev = (tt_fixed - 1) % self.T
        prev_ok = (
            (self.ep_id[ee, tprev] == episode)
            & self.valid[ee, tprev]
            & ~self.ep_start[ee, tt_fixed]
        )
        previous_actions = self.a[ee, tprev]
        hist_actions = torch.where(prev_ok[..., None], previous_actions, 0.0)
        return StartBatch(
            state=self.s[e, t],
            xi=self.xi[e, t],
            frame=self.frame[e, t],
            prev_action=hist_actions[-1],
            hist_states=hist_states,
            hist_actions=hist_actions,
        )
