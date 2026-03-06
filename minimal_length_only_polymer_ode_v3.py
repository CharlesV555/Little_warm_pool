"""
minimal_length_only_polymer_ode.py

A minimal ODE model for prebiotic polymer dynamics when catalytic activity is
assigned randomly and polymer composition is not used. In this coarse-grained
view, species are indexed only by polymer length n = 1..Lmax.

State:
    x[n-1] = concentration of polymers of length n

Reactions (terminal-only):
    X_n + X_1  <->  X_{n+1}    for n = 1..Lmax-1

Kinetics:
    forward_n = (k_f0[n] + sum_c alpha_f[c,n] * x_c) * x_n * x_1
    reverse_n = (k_r0[n] + sum_c alpha_r[c,n] * x_c) * x_{n+1}

ODE:
    dX_1/dt includes food inflow, decay, and all monomer consumption/release
    dX_n/dt includes production from n-1, loss to n+1, reverse reactions, decay

This is the minimal scheme consistent with the user's modeling decision:
if catalytic activity is assigned independently of polymer composition,
sequence identity is not informative and a length-only distribution is the
natural coarse-graining.

Requirements:
    numpy
    scipy
    matplotlib
"""

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import random

@dataclass
class ModelParams:
    Lmax: int = 8
    food_inflow_len1: float = 0.08
    decay_base: float = 0.02
    decay_len_slope: float = 0.0

    # spontaneous rates for X_n + X_1 <-> X_{n+1}, indexed by n=1..Lmax-1
    k_f0: float = 1e-4
    k_r0: float = 5e-5

    # sparse random catalysis
    p_is_catalyst: float = 0.6
    p_catalyzes_step: float = 0.25
    cat_low: float = 1e1
    cat_high: float = 1e3

    # numerics
    t_end: float = 400.0
    n_eval: int = 2000
    seed: int = 123


class LengthOnlyPolymerModel:
    def __init__(self, params: ModelParams):
        self.p = params
        self.rng = np.random.default_rng(params.seed)
        self.lengths = np.arange(1, params.Lmax + 1)

        # reaction step n means X_n + X_1 <-> X_{n+1}, for n=1..Lmax-1
        self.n_steps = params.Lmax - 1

        self.alpha_f, self.alpha_r = self._sample_random_catalysis()
        self.decay = self._build_decay_vector()

    def _log_uniform(self, low: float, high: float) -> float:
        return 10 ** self.rng.uniform(np.log10(low), np.log10(high))

    def _build_decay_vector(self) -> np.ndarray:
        # decay for lengths 1..Lmax
        return np.array([
            self.p.decay_base + self.p.decay_len_slope * n
            for n in self.lengths
        ], dtype=float)

    def _sample_random_catalysis(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        alpha_f[c, n-1] = catalytic enhancement contributed by catalyst length c+1
                          to forward step X_n + X_1 -> X_{n+1}
        alpha_r[c, n-1] = catalytic enhancement for reverse step X_{n+1} -> X_n + X_1
        """
        L = self.p.Lmax
        S = self.n_steps

        alpha_f = np.zeros((L, S), dtype=float)
        alpha_r = np.zeros((L, S), dtype=float)

        catalyst_mask = self.rng.random(L) < self.p.p_is_catalyst

        for c in range(L):
            if not catalyst_mask[c]:
                continue
            for s in range(S):
                if self.rng.random() < self.p.p_catalyzes_step:
                    alpha_f[c, s] = self._log_uniform(self.p.cat_low, self.p.cat_high)
                if self.rng.random() < self.p.p_catalyzes_step:
                    alpha_r[c, s] = self._log_uniform(self.p.cat_low, self.p.cat_high)

        return alpha_f, alpha_r

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        x = np.maximum(x, 0.0)
        dx = np.zeros_like(x)

        # inflow only for monomer X_1
        dx[0] += self.p.food_inflow_len1

        # first-order decay
        dx -= self.decay * x

        x1 = x[0]

        # reaction steps n=1..Lmax-1
        # step index s corresponds to n = s+1, reaction X_n + X_1 <-> X_{n+1}
        for s in range(self.n_steps):
            n_idx = s          # X_n at x[s]
            np1_idx = s + 1    # X_{n+1} at x[s+1]

            kf_eff = self.p.k_f0 + np.dot(self.alpha_f[:, s], x)
            kr_eff = self.p.k_r0 + np.dot(self.alpha_r[:, s], x)

            v_f = kf_eff * x[n_idx] * x1
            v_r = kr_eff * x[np1_idx]

            # X_n + X_1 <-> X_{n+1}
            dx[n_idx] += -v_f + v_r
            dx[0]     += -v_f + v_r
            dx[np1_idx] += +v_f - v_r

        return dx

    def simulate(self, x0: np.ndarray = None):
        if x0 is None:
            x0 = np.zeros(self.p.Lmax, dtype=float)
            x0[0] = 1.0  # initial monomer concentration

        t_eval = np.linspace(0.0, self.p.t_end, self.p.n_eval)
        sol = solve_ivp(
            self.rhs,
            (0.0, self.p.t_end),
            x0,
            t_eval=t_eval,
            method="LSODA",
            rtol=1e-7,
            atol=1e-10
        )
        return sol

    def random_initial_conditions(self, n_trials: int = 20, sigma: float = 1.0):
        base = np.full(self.p.Lmax, 1e-6, dtype=float)
        base[0] = 1.0
        xs = []
        for _ in range(n_trials):
            noise = self.rng.lognormal(mean=0.0, sigma=sigma, size=self.p.Lmax)
            xs.append(base * noise)
        return xs

    def scan_endpoints(self, n_trials: int = 20, sigma: float = 1.0) -> np.ndarray:
        endpoints = []
        for x0 in self.random_initial_conditions(n_trials=n_trials, sigma=sigma):
            sol = self.simulate(x0=x0)
            endpoints.append(sol.y[:, -1])
        return np.array(endpoints)

    def report(self) -> Dict[str, np.ndarray]:
        return {
            "alpha_f": self.alpha_f.copy(),
            "alpha_r": self.alpha_r.copy(),
            "decay": self.decay.copy(),
            "lengths": self.lengths.copy(),
        }


def plot_trajectory(sol, title="Length-only polymer ODE"):
    plt.figure(figsize=(9, 6))
    Lmax = sol.y.shape[0]
    for i in range(Lmax):
        plt.plot(sol.t, sol.y[i], label=f"L={i+1}")
    plt.xlabel("time")
    plt.ylabel("concentration")
    plt.title(title)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.show()


def plot_endpoint_distribution(endpoints: np.ndarray):
    total_mass = endpoints.sum(axis=1)
    mean_length = (endpoints * np.arange(1, endpoints.shape[1] + 1)).sum(axis=1) / np.maximum(total_mass, 1e-12)

    plt.figure(figsize=(7, 5))
    plt.scatter(total_mass, mean_length)
    plt.xlabel("total concentration")
    plt.ylabel("mean polymer length")
    plt.title("Endpoint summary across initial conditions")
    plt.tight_layout()
    plt.show()



def plot_catalytic_heatmaps(model):
    """
    Show two side-by-side heatmaps:
      - left: forward catalytic matrix alpha_f
      - right: reverse catalytic matrix alpha_r

    Rows: catalyst length
    Columns: reaction step n, meaning X_n + X_1 <-> X_{n+1}

    The spontaneous/background rates k_f0 and k_r0 are annotated as the
    "cosmic microwave background" of this universe.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

    vmax = max(
        np.max(model.alpha_f) if model.alpha_f.size else 0.0,
        np.max(model.alpha_r) if model.alpha_r.size else 0.0,
        1.0,
    )

    im0 = axes[0].imshow(
        model.alpha_f,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        vmin=0.0,
        vmax=vmax,
    )
    axes[0].set_title("Forward catalysis heatmap $k_f$")
    axes[0].set_xlabel("reaction step: $X_n + X_1 \\to X_{n+1}$")
    axes[0].set_ylabel("catalyst length")
    axes[0].set_xticks(np.arange(model.n_steps))
    axes[0].set_xticklabels([f"{n}->{n+1}" for n in range(1, model.p.Lmax)], rotation=45, ha="right")
    axes[0].set_yticks(np.arange(model.p.Lmax))
    axes[0].set_yticklabels([f"L={n}" for n in range(1, model.p.Lmax + 1)])
    cbar0 = fig.colorbar(im0, ax=axes[0])
    cbar0.set_label("catalytic enhancement")

    axes[0].text(
        0.02, 1.08,
        f'Universe background radiation: spontaneous $k_f^0 = {model.p.k_f0:.2e}$',
        transform=axes[0].transAxes,
        fontsize=10,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", alpha=0.9),
    )

    im1 = axes[1].imshow(
        model.alpha_r,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        vmin=0.0,
        vmax=vmax,
    )
    axes[1].set_title("Reverse catalysis heatmap $k_r$")
    axes[1].set_xlabel("reaction step: $X_{n+1} \\to X_n + X_1$")
    axes[1].set_ylabel("catalyst length")
    axes[1].set_xticks(np.arange(model.n_steps))
    axes[1].set_xticklabels([f"{n+1}->{n}" for n in range(1, model.p.Lmax)], rotation=45, ha="right")
    axes[1].set_yticks(np.arange(model.p.Lmax))
    axes[1].set_yticklabels([f"L={n}" for n in range(1, model.p.Lmax + 1)])
    cbar1 = fig.colorbar(im1, ax=axes[1])
    cbar1.set_label("catalytic enhancement")

    axes[1].text(
        0.02, 1.08,
        f'Universe background radiation: spontaneous $k_r^0 = {model.p.k_r0:.2e}$',
        transform=axes[1].transAxes,
        fontsize=10,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", alpha=0.9),
    )

    fig.suptitle("Catalytic landscape in one sampled universe", fontsize=14)
    plt.show()


def plot_universe_summary(model, sol, endpoints):
    """
    Single large figure summarizing one sampled universe:
      - seed and parameter text
      - forward/reverse catalytic heatmaps
      - trajectory plot
      - endpoint distribution plot
      - final concentrations text
    """
    fig = plt.figure(figsize=(16, 12), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[0.9, 1.2, 1.2])

    ax_text = fig.add_subplot(gs[0, :])
    ax_kf = fig.add_subplot(gs[1, 0])
    ax_kr = fig.add_subplot(gs[1, 1])
    ax_traj = fig.add_subplot(gs[2, 0])
    ax_end = fig.add_subplot(gs[2, 1])

    # ---------- text panel ----------
    ax_text.axis("off")
    final_lines = [f"L={i}: {val:.6g}" for i, val in enumerate(sol.y[:, -1], start=1)]

    text = (
        f"Universe seed = {model.p.seed}\n"
        f"Lmax = {model.p.Lmax}, food_inflow_len1 = {model.p.food_inflow_len1}, "
        f"decay_base = {model.p.decay_base}, decay_len_slope = {model.p.decay_len_slope}\n"
        f"background rates: k_f0 = {model.p.k_f0:.2e}, k_r0 = {model.p.k_r0:.2e}\n"
        f"random catalysis: p_is_catalyst = {model.p.p_is_catalyst}, "
        f"p_catalyzes_step = {model.p.p_catalyzes_step}, "
        f"cat range = [{model.p.cat_low:.1e}, {model.p.cat_high:.1e}]\n"
        f"numerics: t_end = {model.p.t_end}, n_eval = {model.p.n_eval}, "
        f"endpoint shape = {endpoints.shape}\n\n"
        f"Final concentrations by length:\n" + "    ".join(final_lines)
    )
    ax_text.text(
        0.01, 0.98, text,
        va="top", ha="left", fontsize=11, family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="black", alpha=0.95)
    )

    # ---------- heatmaps ----------
    vmax = max(
        float(np.max(model.alpha_f)) if model.alpha_f.size else 0.0,
        float(np.max(model.alpha_r)) if model.alpha_r.size else 0.0,
        1.0,
    )

    im0 = ax_kf.imshow(
        model.alpha_f, aspect="auto", origin="lower",
        interpolation="nearest", vmin=0.0, vmax=vmax
    )
    ax_kf.set_title("Forward catalysis heatmap $k_f$")
    ax_kf.set_xlabel("reaction step: $X_n + X_1 \\to X_{n+1}$")
    ax_kf.set_ylabel("catalyst length")
    ax_kf.set_xticks(np.arange(model.n_steps))
    ax_kf.set_xticklabels([f"{n}->{n+1}" for n in range(1, model.p.Lmax)], rotation=45, ha="right")
    ax_kf.set_yticks(np.arange(model.p.Lmax))
    ax_kf.set_yticklabels([f"L={n}" for n in range(1, model.p.Lmax + 1)])
    cbar0 = fig.colorbar(im0, ax=ax_kf, fraction=0.046, pad=0.04)
    cbar0.set_label("catalytic enhancement")
    ax_kf.text(
        0.02, 1.05,
        f'Universe background radiation: spontaneous $k_f^0 = {model.p.k_f0:.2e}$',
        transform=ax_kf.transAxes, fontsize=10, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", alpha=0.9),
    )

    im1 = ax_kr.imshow(
        model.alpha_r, aspect="auto", origin="lower",
        interpolation="nearest", vmin=0.0, vmax=vmax
    )
    ax_kr.set_title("Reverse catalysis heatmap $k_r$")
    ax_kr.set_xlabel("reaction step: $X_{n+1} \\to X_n + X_1$")
    ax_kr.set_ylabel("catalyst length")
    ax_kr.set_xticks(np.arange(model.n_steps))
    ax_kr.set_xticklabels([f"{n+1}->{n}" for n in range(1, model.p.Lmax)], rotation=45, ha="right")
    ax_kr.set_yticks(np.arange(model.p.Lmax))
    ax_kr.set_yticklabels([f"L={n}" for n in range(1, model.p.Lmax + 1)])
    cbar1 = fig.colorbar(im1, ax=ax_kr, fraction=0.046, pad=0.04)
    cbar1.set_label("catalytic enhancement")
    ax_kr.text(
        0.02, 1.05,
        f'Universe background radiation: spontaneous $k_r^0 = {model.p.k_r0:.2e}$',
        transform=ax_kr.transAxes, fontsize=10, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", alpha=0.9),
    )

    # ---------- trajectory ----------
    for i in range(sol.y.shape[0]):
        ax_traj.plot(sol.t, sol.y[i], label=f"L={i+1}")
    ax_traj.set_xlabel("time")
    ax_traj.set_ylabel("concentration")
    ax_traj.set_title("Length-only polymer ODE trajectory")
    ax_traj.legend(ncol=2, fontsize=9)

    # ---------- endpoints ----------
    total_mass = endpoints.sum(axis=1)
    mean_length = (endpoints * np.arange(1, endpoints.shape[1] + 1)).sum(axis=1) / np.maximum(total_mass, 1e-12)
    ax_end.scatter(total_mass, mean_length)
    ax_end.set_xlabel("total concentration")
    ax_end.set_ylabel("mean polymer length")
    ax_end.set_title("Endpoint summary across initial conditions")

    fig.suptitle("Minimal length-only polymer universe summary", fontsize=16)
    plt.show()

def main():
    params = ModelParams(
        Lmax=8,
        food_inflow_len1=0.08,
        decay_base=0.02,
        decay_len_slope=0.0,
        k_f0=1e-4,
        k_r0=5e-5,
        p_is_catalyst=0.6,
        p_catalyzes_step=0.25,
        cat_low=1e1,
        cat_high=1e3,
        t_end=1200.0,
        n_eval=2000,
        seed=random.randint(0, 1_000_000),
        # seed = 982823,
    )

    model = LengthOnlyPolymerModel(params)

    print("seed", model.p.seed)

    sol = model.simulate()
    endpoints = model.scan_endpoints(n_trials=24, sigma=1.0)

    plot_universe_summary(model, sol, endpoints)


if __name__ == "__main__":
    main()
