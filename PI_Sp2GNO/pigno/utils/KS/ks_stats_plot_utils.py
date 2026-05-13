"""
KS Statistics Plotting Utilities
================================
8-Panel Chaos-Aware Evaluation Figure for 1D Kuramoto-Sivashinsky (KS)

Addresses reviewer comment: "If it is chaotic, it is practically impossible to 
recover the same trajectories... Maybe report some statistics about the solution."

For chaotic KS, long-horizon trajectory matching is not expected; 
we compare invariant/statistical signatures instead.
"""

import numpy as np
import matplotlib as mpl
mpl.use('agg')
import matplotlib.pyplot as plt
from scipy import stats
from scipy.fft import fft, fftfreq
import os
import logging


def compute_global_ensemble_moments(u_gt, u_pr, mask_t=None):
    """
    Compute global ensemble moments over all samples, time points, and spatial points.
    
    Args:
        u_gt: Ground truth array of shape (N, Nt, Nx)
        u_pr: Prediction array of shape (N, Nt, Nx)
        mask_t: Boolean mask for time indices (post-transient). If None, uses all times.
    
    Returns:
        dict: Dictionary containing GT and Pred statistics
    """
    if mask_t is None:
        mask_t = np.ones(u_gt.shape[1], dtype=bool)
    
    # Flatten post-transient samples
    U_GT = u_gt[:, mask_t, :].ravel()
    U_PR = u_pr[:, mask_t, :].ravel()
    
    # Compute moments
    results = {
        'GT': {
            'mean': np.mean(U_GT),
            'variance': np.var(U_GT),
            'skewness': stats.skew(U_GT),
            'kurtosis': stats.kurtosis(U_GT, fisher=False)  # Raw kurtosis (not excess)
        },
        'Pred': {
            'mean': np.mean(U_PR),
            'variance': np.var(U_PR),
            'skewness': stats.skew(U_PR),
            'kurtosis': stats.kurtosis(U_PR, fisher=False)
        }
    }
    
    # Compute errors
    results['Error'] = {
        'mean': np.abs(results['GT']['mean'] - results['Pred']['mean']),
        'variance': np.abs(results['GT']['variance'] - results['Pred']['variance']),
        'skewness': np.abs(results['GT']['skewness'] - results['Pred']['skewness']),
        'kurtosis': np.abs(results['GT']['kurtosis'] - results['Pred']['kurtosis'])
    }
    
    return results


def _rms_over_space(arr):
    """RMS over the last axis (space)."""
    return np.sqrt(np.mean(arr ** 2, axis=-1))


def estimate_attractor_distance_D(u_gt, n_pairs=4096, seed=0, t0_idx=0):
    """
    Estimate attractor distance scale:
        D = < ||u(t_i) - u(t_j)||^2 >^{1/2}
    using random state pairs sampled from u_gt.

    Uses RMS over space for the norm (so D has same units as u).
    """
    if u_gt.ndim != 3:
        raise ValueError(f"u_gt must have shape (N, Nt, Nx), got {u_gt.shape}")

    states = u_gt[:, t0_idx:, :].reshape(-1, u_gt.shape[-1])
    n_states = states.shape[0]
    if n_states < 2:
        raise ValueError("Not enough states to estimate D (need >=2).")

    rng = np.random.default_rng(seed)
    i_idx = rng.integers(0, n_states, size=n_pairs)
    j_idx = rng.integers(0, n_states, size=n_pairs)
    diffs = states[i_idx] - states[j_idx]
    return float(np.sqrt(np.mean(np.mean(diffs ** 2, axis=-1))))


def plot_ensemble_error_vs_lyapunov_time(
    u_gt,
    u_pr,
    t,
    tau_L,
    output_dir,
    epoch,
    ntest,
    L=None,
    max_tau_multiple=4.0,
    D_pairs=4096,
    D_seed=0,
    D_t0=None,
    quantile_band=None,
    label="Sp2GNO",
):
    """
    Paper-style plot (Fig. 7-like): ensemble-averaged prediction error vs t/τ_L,
    normalized by attractor distance D.

    y(t) = < ||u - u_hat|| > / D, with ||·|| computed as RMS over space.
    """
    if u_gt.shape != u_pr.shape:
        raise ValueError(f"u_gt and u_pr must have same shape, got {u_gt.shape} vs {u_pr.shape}")
    if t.shape[0] != u_gt.shape[1]:
        raise ValueError(f"t must have length Nt={u_gt.shape[1]}, got {t.shape[0]}")
    if tau_L <= 0:
        raise ValueError(f"tau_L must be > 0, got {tau_L}")

    t0_idx = 0
    if D_t0 is not None:
        t0_idx = int(np.searchsorted(t, D_t0, side="left"))
        t0_idx = max(0, min(t0_idx, u_gt.shape[1] - 1))

    D = estimate_attractor_distance_D(u_gt, n_pairs=D_pairs, seed=D_seed, t0_idx=t0_idx)
    err_rms = _rms_over_space(u_pr - u_gt)  # (N, Nt)
    err_mean = np.mean(err_rms, axis=0) / (D + 1e-12)

    x = t / tau_L
    mask = np.ones_like(x, dtype=bool)
    if max_tau_multiple is not None:
        mask = x <= float(max_tau_multiple)

    plt.close("all")
    mpl.rcParams['font.family'] = ['serif']
    fig, ax = plt.subplots(figsize=(5.0, 3.6), dpi=200)

    ax.plot(x[mask], err_mean[mask], lw=2.0, label=label)

    if quantile_band is not None:
        q_lo, q_hi = quantile_band
        err_lo = np.quantile(err_rms, q_lo, axis=0) / (D + 1e-12)
        err_hi = np.quantile(err_rms, q_hi, axis=0) / (D + 1e-12)
        ax.fill_between(x[mask], err_lo[mask], err_hi[mask], alpha=0.2, linewidth=0)

    ax.set_xlabel(r"$t/\tau_L$")
    ax.set_ylabel(r"$\langle \|u-\hat{u}\| \rangle / D$")
    ax.set_xlim(0, np.max(x[mask]) if np.any(mask) else np.max(x))
    ymax = np.nanmax(err_mean[mask]) if np.any(mask) else np.nanmax(err_mean)
    if quantile_band is not None:
        ymax = np.nanmax([ymax, np.nanmax(err_hi[mask])])
    if not np.isfinite(ymax):
        ymax = 1.0
    ax.set_ylim(0, ymax * 1.05)
    title = f"Ensemble error (N={ntest})"
    if L is not None:
        title += f", L={L:.3g}"
    ax.set_title(title)
    ax.grid(True, alpha=0.3, linewidth=0.8)
    ax.legend(frameon=False, fontsize=9)

    os.makedirs(output_dir, exist_ok=True)
    base = os.path.join(output_dir, f"ks_ensemble_error_vs_lyapunov_epoch{epoch:03d}_N{ntest}")
    fig.savefig(base + ".png", bbox_inches="tight", dpi=300)
    fig.savefig(base + ".pdf", bbox_inches="tight")
    plt.close(fig)

    return {
        "D": float(D),
        "tau_L": float(tau_L),
        "max_tau_multiple": None if max_tau_multiple is None else float(max_tau_multiple),
        "D_pairs": int(D_pairs),
        "D_seed": int(D_seed),
        "D_t0": None if D_t0 is None else float(D_t0),
    }


def print_moments_table(moments, logger=None):
    """
    Print and log the global ensemble moments table.
    
    Args:
        moments: Dictionary from compute_global_ensemble_moments
        logger: Optional logger instance
    
    Returns:
        table: The formatted table string
    """
    table = """
| Statistic | GT | Prediction | Error |
|---|---:|---:|---:|
| Mean | {:.6f} | {:.6f} | {:.6e} |
| Variance | {:.6f} | {:.6f} | {:.6e} |
| Skewness | {:.6f} | {:.6f} | {:.6e} |
| Kurtosis (raw) | {:.6f} | {:.6f} | {:.6e} |
""".format(
        moments['GT']['mean'], moments['Pred']['mean'], moments['Error']['mean'],
        moments['GT']['variance'], moments['Pred']['variance'], moments['Error']['variance'],
        moments['GT']['skewness'], moments['Pred']['skewness'], moments['Error']['skewness'],
        moments['GT']['kurtosis'], moments['Pred']['kurtosis'], moments['Error']['kurtosis']
    )
    
    # Only print once (either to logger or stdout, not both)
    if logger:
        logger.info("Global Ensemble Moments:" + table)
    else:
        print(table)
    
    return table


def compute_spatial_mean_vs_time(u, axis_space=2):
    """
    Compute spatial mean for each trajectory at each time step.
    
    Args:
        u: Array of shape (N, Nt, Nx)
        axis_space: Axis for spatial dimension
    
    Returns:
        mu: Array of shape (N, Nt) - spatial mean per trajectory per time
    """
    return np.mean(u, axis=axis_space)


def compute_spatial_std_vs_time(u, axis_space=2):
    """
    Compute spatial standard deviation for each trajectory at each time step.
    
    Args:
        u: Array of shape (N, Nt, Nx)
        axis_space: Axis for spatial dimension
    
    Returns:
        sigma: Array of shape (N, Nt) - spatial std per trajectory per time
    """
    return np.std(u, axis=axis_space)


def compute_energy_vs_time(u, dx=None, L=None):
    """
    Compute energy E(t) = (1/L) * integral(u^2 dx) for each trajectory.
    
    Args:
        u: Array of shape (N, Nt, Nx)
        dx: Grid spacing (optional)
        L: Domain length (optional)
    
    Returns:
        E: Array of shape (N, Nt) - energy per trajectory per time
    """
    Nx = u.shape[2]
    # E(t) = (1/Nx) * sum(u^2) which is equivalent to spatial average of u^2
    return np.mean(u**2, axis=2)


def compute_spatial_spectrum(u, L, mask_t=None):
    """
    Compute time+ensemble averaged spatial energy spectrum E(k).
    
    Args:
        u: Array of shape (N, Nt, Nx)
        L: Domain length
        mask_t: Boolean mask for time indices
    
    Returns:
        k: Wavenumber array
        E_k: Energy spectrum
    """
    N, Nt, Nx = u.shape
    if mask_t is None:
        mask_t = np.ones(Nt, dtype=bool)
    
    # Wavenumbers
    k = fftfreq(Nx, d=L/Nx) * 2 * np.pi
    k_pos = k[:Nx//2]
    
    # Compute FFT for each snapshot and average
    E_k = np.zeros(Nx//2)
    count = 0
    
    for i in range(N):
        for t_idx in range(Nt):
            if mask_t[t_idx]:
                u_hat = fft(u[i, t_idx, :])
                E_k += np.abs(u_hat[:Nx//2])**2
                count += 1
    
    E_k /= count
    
    return k_pos, E_k


def compute_spatial_autocorrelation(u, dx, L, mask_t=None):
    """
    Compute spatial autocorrelation C_x(Δx) using periodic boundary conditions.
    
    Args:
        u: Array of shape (N, Nt, Nx)
        dx: Grid spacing
        L: Domain length
        mask_t: Boolean mask for time indices
    
    Returns:
        delta_x: Lag array
        C_x: Autocorrelation values
    """
    N, Nt, Nx = u.shape
    if mask_t is None:
        mask_t = np.ones(Nt, dtype=bool)
    
    # Remove mean at each time step
    u_tilde = u - np.mean(u, axis=2, keepdims=True)
    
    # Compute correlation using FFT (for efficiency with periodic BC)
    C_x = np.zeros(Nx//2 + 1)
    var_sum = 0
    count = 0
    
    for i in range(N):
        for t_idx in range(Nt):
            if mask_t[t_idx]:
                u_t = u_tilde[i, t_idx, :]
                # FFT-based circular correlation
                u_hat = fft(u_t)
                corr = np.real(np.fft.ifft(u_hat * np.conj(u_hat)))
                C_x += corr[:Nx//2 + 1]
                var_sum += np.var(u_t) * Nx
                count += 1
    
    # Normalize
    C_x = C_x / var_sum if var_sum > 0 else C_x
    
    delta_x = np.arange(Nx//2 + 1) * dx
    
    return delta_x, C_x


def compute_temporal_autocorrelation(u, dt, probe_idx, mask_t=None, max_lag=None):
    """
    Compute temporal autocorrelation C_t(Δt) at a probe location.
    
    Args:
        u: Array of shape (N, Nt, Nx)
        dt: Time step
        probe_idx: Spatial index for probe location
        mask_t: Boolean mask for time indices
        max_lag: Maximum lag to compute (in time steps)
    
    Returns:
        tau: Lag array (time)
        C_t: Autocorrelation values
    """
    N, Nt, Nx = u.shape
    if mask_t is None:
        mask_t = np.ones(Nt, dtype=bool)
    
    # Get valid time indices
    valid_t = np.where(mask_t)[0]
    Nt_valid = len(valid_t)
    
    if max_lag is None:
        max_lag = min(Nt_valid // 2, 200)
    
    C_t = np.zeros(max_lag + 1)
    
    for i in range(N):
        # Extract probe signal for valid times
        signal = u[i, valid_t, probe_idx]
        signal = signal - np.mean(signal)  # Remove mean
        var = np.var(signal)
        
        if var > 1e-10:
            for lag in range(max_lag + 1):
                if lag < Nt_valid:
                    corr = np.mean(signal[:Nt_valid-lag] * signal[lag:])
                    C_t[lag] += corr / var
    
    C_t /= N
    tau = np.arange(max_lag + 1) * dt
    
    return tau, C_t


def compute_temporal_moments_at_locations(u, mask_t=None):
    """
    Compute time moments (mean and std) at each spatial location.
    
    Args:
        u: Array of shape (N, Nt, Nx)
        mask_t: Boolean mask for time indices
    
    Returns:
        m_t: Time mean at each location, shape (N, Nx)
        s_t: Time std at each location, shape (N, Nx)
    """
    if mask_t is None:
        mask_t = np.ones(u.shape[1], dtype=bool)
    
    u_masked = u[:, mask_t, :]
    m_t = np.mean(u_masked, axis=1)  # (N, Nx)
    s_t = np.std(u_masked, axis=1)   # (N, Nx)
    
    return m_t, s_t


def plot_8panel_statistics(u_gt, u_pr, t, x, L, output_dir, epoch, ntest,
                           t0=None, quantile_band=(0.1, 0.9)):
    """
    Create the 8-panel chaos-aware evaluation figure.
    
    Args:
        u_gt: Ground truth array of shape (N, Nt, Nx)
        u_pr: Prediction array of shape (N, Nt, Nx)
        t: Time array of shape (Nt,)
        x: Spatial coordinate array of shape (Nx,)
        L: Domain length
        output_dir: Directory to save the figure
        epoch: Checkpoint epoch
        ntest: Number of test samples
        t0: Start time for post-transient window (optional)
        quantile_band: Tuple of (lower, upper) quantiles for uncertainty bands
    """
    plt.close("all")
    mpl.rcParams['font.family'] = ['serif']
    mpl.rcParams['font.size'] = 11
    
    N, Nt, Nx = u_gt.shape
    dt = t[1] - t[0] if len(t) > 1 else 0.1
    dx = x[1] - x[0] if len(x) > 1 else L / Nx
    
    # Create post-transient mask
    if t0 is not None:
        mask_t = t >= t0
    else:
        mask_t = np.ones(Nt, dtype=bool)
    
    # Compute global moments (don't print here - will be printed by caller if needed)
    moments = compute_global_ensemble_moments(u_gt, u_pr, mask_t)
    
    # Compute relative MSE for title
    rel_mse = np.mean((u_pr - u_gt) ** 2) / np.mean(u_gt ** 2)
    
    # Create figure
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), dpi=150)
    
    q_low, q_high = quantile_band
    
    # ===== Panel A: Spatial Mean Conservation vs Time =====
    ax = axes[0, 0]
    mu_gt = compute_spatial_mean_vs_time(u_gt)  # (N, Nt)
    mu_pr = compute_spatial_mean_vs_time(u_pr)
    
    mu_gt_mean = np.mean(mu_gt, axis=0)
    mu_pr_mean = np.mean(mu_pr, axis=0)
    mu_gt_low = np.quantile(mu_gt, q_low, axis=0)
    mu_gt_high = np.quantile(mu_gt, q_high, axis=0)
    mu_pr_low = np.quantile(mu_pr, q_low, axis=0)
    mu_pr_high = np.quantile(mu_pr, q_high, axis=0)
    
    ax.fill_between(t, mu_gt_low, mu_gt_high, alpha=0.3, color='blue')
    ax.fill_between(t, mu_pr_low, mu_pr_high, alpha=0.3, color='red')
    ax.plot(t, mu_gt_mean, 'b-', linewidth=2, label='GT')
    ax.plot(t, mu_pr_mean, 'r--', linewidth=2, label='Pred')
    ax.set_xlabel('Time $t$')
    ax.set_ylabel(r'$\overline{\mu}(t)$')
    ax.set_title('(A) Spatial Mean vs Time')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # ===== Panel B: Spatial Std vs Time =====
    ax = axes[0, 1]
    sigma_gt = compute_spatial_std_vs_time(u_gt)  # (N, Nt)
    sigma_pr = compute_spatial_std_vs_time(u_pr)
    
    sigma_gt_mean = np.mean(sigma_gt, axis=0)
    sigma_pr_mean = np.mean(sigma_pr, axis=0)
    sigma_gt_low = np.quantile(sigma_gt, q_low, axis=0)
    sigma_gt_high = np.quantile(sigma_gt, q_high, axis=0)
    sigma_pr_low = np.quantile(sigma_pr, q_low, axis=0)
    sigma_pr_high = np.quantile(sigma_pr, q_high, axis=0)
    
    ax.fill_between(t, sigma_gt_low, sigma_gt_high, alpha=0.3, color='blue')
    ax.fill_between(t, sigma_pr_low, sigma_pr_high, alpha=0.3, color='red')
    ax.plot(t, sigma_gt_mean, 'b-', linewidth=2, label='GT')
    ax.plot(t, sigma_pr_mean, 'r--', linewidth=2, label='Pred')
    ax.set_xlabel('Time $t$')
    ax.set_ylabel(r'$\overline{\sigma}(t)$')
    ax.set_title('(B) Spatial Std vs Time')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # ===== Panel C: Time-Averaged PDF of u =====
    ax = axes[0, 2]
    U_GT_flat = u_gt[:, mask_t, :].ravel()
    U_PR_flat = u_pr[:, mask_t, :].ravel()
    
    bins = np.linspace(min(U_GT_flat.min(), U_PR_flat.min()),
                       max(U_GT_flat.max(), U_PR_flat.max()), 100)
    
    ax.hist(U_GT_flat, bins=bins, density=True, alpha=0.5, color='blue', label='GT')
    ax.hist(U_PR_flat, bins=bins, density=True, alpha=0.5, color='red', label='Pred')
    ax.set_xlabel('$u$')
    ax.set_ylabel('PDF')
    ax.set_title('(C) PDF of $u$ (post-transient)')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # ===== Panel D: Temporal Moments at Each Location =====
    ax = axes[0, 3]
    m_t_gt, s_t_gt = compute_temporal_moments_at_locations(u_gt, mask_t)
    m_t_pr, s_t_pr = compute_temporal_moments_at_locations(u_pr, mask_t)
    
    # Ensemble statistics for mean
    m_t_gt_mean = np.mean(m_t_gt, axis=0)
    m_t_pr_mean = np.mean(m_t_pr, axis=0)
    m_t_gt_low = np.quantile(m_t_gt, q_low, axis=0)
    m_t_gt_high = np.quantile(m_t_gt, q_high, axis=0)
    m_t_pr_low = np.quantile(m_t_pr, q_low, axis=0)
    m_t_pr_high = np.quantile(m_t_pr, q_high, axis=0)
    
    # Ensemble statistics for std
    s_t_gt_mean = np.mean(s_t_gt, axis=0)
    s_t_pr_mean = np.mean(s_t_pr, axis=0)
    s_t_gt_low = np.quantile(s_t_gt, q_low, axis=0)
    s_t_gt_high = np.quantile(s_t_gt, q_high, axis=0)
    s_t_pr_low = np.quantile(s_t_pr, q_low, axis=0)
    s_t_pr_high = np.quantile(s_t_pr, q_high, axis=0)
    
    # Create twin axis for std
    ax2 = ax.twinx()
    
    # Plot mean with uncertainty bands
    ax.fill_between(x, m_t_gt_low, m_t_gt_high, alpha=0.2, color='blue')
    ax.fill_between(x, m_t_pr_low, m_t_pr_high, alpha=0.2, color='red')
    l1, = ax.plot(x, m_t_gt_mean, 'b-', linewidth=2, label='GT Mean')
    l2, = ax.plot(x, m_t_pr_mean, 'r--', linewidth=2, label='Pred Mean')
    
    # Plot std with uncertainty bands on twin axis
    ax2.fill_between(x, s_t_gt_low, s_t_gt_high, alpha=0.15, color='blue')
    ax2.fill_between(x, s_t_pr_low, s_t_pr_high, alpha=0.15, color='red')
    l3, = ax2.plot(x, s_t_gt_mean, 'b:', linewidth=2, label='GT Std')
    l4, = ax2.plot(x, s_t_pr_mean, 'r-.', linewidth=2, label='Pred Std')
    
    ax.set_xlabel('$x$')
    ax.set_ylabel('Time Mean', color='black')
    ax2.set_ylabel('Time Std', color='gray')
    ax.set_title('(D) Temporal Moments')
    
    # Legend in top-right corner
    lines = [l1, l2, l3, l4]
    ax.legend(lines, [l.get_label() for l in lines], loc='upper right', fontsize=8,
              framealpha=0.9, ncol=2)
    ax.grid(True, alpha=0.3)
    
    # ===== Panel E: Spatial Energy Spectrum E(k) =====
    ax = axes[1, 0]
    k_gt, E_k_gt = compute_spatial_spectrum(u_gt, L, mask_t)
    k_pr, E_k_pr = compute_spatial_spectrum(u_pr, L, mask_t)
    
    # Skip k=0
    ax.semilogy(k_gt[1:], E_k_gt[1:], 'b-', linewidth=2, label='GT')
    ax.semilogy(k_pr[1:], E_k_pr[1:], 'r--', linewidth=2, label='Pred')
    ax.set_xlabel('Wavenumber $k$')
    ax.set_ylabel('$E(k)$')
    ax.set_title('(E) Spatial Energy Spectrum')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3, which='both')
    
    # ===== Panel F: Spatial Autocorrelation C_x(Δx) =====
    ax = axes[1, 1]
    delta_x_gt, C_x_gt = compute_spatial_autocorrelation(u_gt, dx, L, mask_t)
    delta_x_pr, C_x_pr = compute_spatial_autocorrelation(u_pr, dx, L, mask_t)
    
    # Plot up to L/2
    max_idx = len(delta_x_gt)
    ax.plot(delta_x_gt[:max_idx], C_x_gt[:max_idx], 'b-', linewidth=2, label='GT')
    ax.plot(delta_x_pr[:max_idx], C_x_pr[:max_idx], 'r--', linewidth=2, label='Pred')
    ax.set_xlabel(r'$\Delta x$')
    ax.set_ylabel(r'$C_x(\Delta x)$')
    ax.set_title('(F) Spatial Autocorrelation')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    
    # ===== Panel G: Temporal Autocorrelation C_t(Δt) =====
    ax = axes[1, 2]
    probe_idx = Nx // 3  # Probe location
    max_lag = min(Nt // 4, 200)
    
    tau_gt, C_t_gt = compute_temporal_autocorrelation(u_gt, dt, probe_idx, mask_t, max_lag)
    tau_pr, C_t_pr = compute_temporal_autocorrelation(u_pr, dt, probe_idx, mask_t, max_lag)
    
    ax.plot(tau_gt, C_t_gt, 'b-', linewidth=2, label='GT')
    ax.plot(tau_pr, C_t_pr, 'r--', linewidth=2, label='Pred')
    ax.set_xlabel(r'$\tau$')
    ax.set_ylabel(r'$C_t(\tau)$')
    ax.set_title(f'(G) Temporal Autocorrelation (probe at $x$={x[probe_idx]:.1f})')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    
    # ===== Panel H: Energy E(t) vs Time =====
    ax = axes[1, 3]
    E_gt = compute_energy_vs_time(u_gt, dx, L)  # (N, Nt)
    E_pr = compute_energy_vs_time(u_pr, dx, L)
    
    E_gt_mean = np.mean(E_gt, axis=0)
    E_pr_mean = np.mean(E_pr, axis=0)
    E_gt_low = np.quantile(E_gt, q_low, axis=0)
    E_gt_high = np.quantile(E_gt, q_high, axis=0)
    E_pr_low = np.quantile(E_pr, q_low, axis=0)
    E_pr_high = np.quantile(E_pr, q_high, axis=0)
    
    ax.fill_between(t, E_gt_low, E_gt_high, alpha=0.3, color='blue')
    ax.fill_between(t, E_pr_low, E_pr_high, alpha=0.3, color='red')
    ax.plot(t, E_gt_mean, 'b-', linewidth=2, label='GT')
    ax.plot(t, E_pr_mean, 'r--', linewidth=2, label='Pred')
    ax.set_xlabel('Time $t$')
    ax.set_ylabel('$E(t)$')
    ax.set_title('(H) Energy vs Time')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Add figure caption
    fig.suptitle(f'KS Chaos-Aware Statistics (Epoch {epoch}, N={ntest}, Post-Transient MSE={rel_mse:.4e})\n'
                 'Note: Due to chaos, pointwise trajectory error saturates; we compare statistical signatures.',
                 fontsize=12, y=1.02)
    
    plt.tight_layout()
    
    # Save figure
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, f'ks_8panel_statistics_epoch{epoch:03d}_N{ntest}.png'),
                bbox_inches='tight', dpi=300)
    plt.savefig(os.path.join(output_dir, f'ks_8panel_statistics_epoch{epoch:03d}_N{ntest}.pdf'),
                bbox_inches='tight')
    plt.close()
    
    return moments


def plot_individual_predictions(t, x, uPred, uTarget, output_dir, epoch, num_cases=4):
    """
    Plots individual prediction contours (Ground Truth, Prediction, Error).
    
    Args:
        t: Time array
        x: Spatial coordinate array
        uPred: Prediction array of shape (N, Nt, Nx)
        uTarget: Target array of shape (N, Nt, Nx)
        output_dir: Directory to save plots
        epoch: Checkpoint epoch
        num_cases: Number of cases to plot
    
    Returns:
        test_mse: Relative MSE
    """
    plt.close("all")
    mpl.rcParams['font.family'] = ['serif']
    
    B = uPred.shape[0]
    case_ids = np.arange(min(num_cases, B))
    
    test_mse = np.mean((uPred - uTarget) ** 2) / np.mean(uTarget ** 2)
    
    fig = plt.figure(figsize=(22, 12), dpi=150)
    for idx, case in enumerate(case_ids):
        row = idx // 2
        col = idx % 2
        
        # Axes positions (tight layout)
        left = 0.05 + col * 0.50
        bottom = 0.58 - row * 0.52
        width = 0.43
        height = 0.13
        vertical_gap = 0.15
        
        ax = []
        for i in range(3):
            ax.append(fig.add_axes([left, bottom - i * vertical_gap, width, height]))
        
        cmap = "viridis"
        
        # Ground Truth
        im0 = ax[0].imshow(uTarget[case].T, interpolation='nearest', cmap=cmap,
                           aspect='auto', extent=[t[0], t[-1], x[0], x[-1]])
        
        # Prediction
        im1 = ax[1].imshow(uPred[case].T, interpolation='nearest', cmap=cmap,
                           aspect='auto', extent=[t[0], t[-1], x[0], x[-1]])
        
        # Error
        error = np.abs(uPred[case].T - uTarget[case].T)
        im2 = ax[2].imshow(error, interpolation='nearest', cmap=cmap,
                           aspect='auto', extent=[t[0], t[-1], x[0], x[-1]])
        
        # Colorbars
        for i, im in enumerate([im0, im1, im2]):
            ax_cbar = fig.add_axes([left + width + 0.01, ax[i].get_position().y0,
                                    0.02, ax[i].get_position().height])
            cbar = mpl.colorbar.ColorbarBase(ax_cbar, cmap=im.get_cmap(), orientation='vertical')
            cbar.mappable.set_clim(im.get_clim())
            cbar.ax.tick_params(labelsize=15)
        
        # Remove axis ticks and labels for a clean look
        for a in ax:
            a.set_ylabel('x', fontsize=30)
            a.set_xticks([])
            a.set_yticks([])
        
        ax[2].set_xlabel('t', fontsize=30)
    
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, f"KSPred_epoch{epoch:03d}_test_mse_{test_mse:.4f}_{num_cases}cases.pdf"),
                bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, f"KSPred_epoch{epoch:03d}_test_mse_{test_mse:.4f}_{num_cases}cases.svg"),
                bbox_inches='tight')
    plt.close()
    
    return test_mse


def save_statistics_results(moments, output_dir, epoch, ntest, rel_mse, u_gt, u_pr):
    """
    Save numerical statistics results to files.
    
    Args:
        moments: Dictionary from compute_global_ensemble_moments
        output_dir: Directory to save results
        epoch: Checkpoint epoch
        ntest: Number of test samples
        rel_mse: Relative MSE
        u_gt: Ground truth array
        u_pr: Prediction array
    """
    import json
    
    results = {
        'epoch': epoch,
        'ntest': ntest,
        'relative_mse': float(rel_mse),
        'mean_abs_error': float(np.mean(np.abs(u_pr - u_gt))),
        'max_abs_error': float(np.max(np.abs(u_pr - u_gt))),
        'global_moments': {
            'GT': {k: float(v) for k, v in moments['GT'].items()},
            'Pred': {k: float(v) for k, v in moments['Pred'].items()},
            'Error': {k: float(v) for k, v in moments['Error'].items()}
        }
    }
    
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, f'ks_statistics_epoch{epoch:03d}_N{ntest}.json'), 'w') as f:
        json.dump(results, f, indent=4)
    
    # Save moments table as markdown (generate table without printing)
    table = """
| Statistic | GT | Prediction | Error |
|---|---:|---:|---:|
| Mean | {:.6f} | {:.6f} | {:.6e} |
| Variance | {:.6f} | {:.6f} | {:.6e} |
| Skewness | {:.6f} | {:.6f} | {:.6e} |
| Kurtosis (raw) | {:.6f} | {:.6f} | {:.6e} |
""".format(
        moments['GT']['mean'], moments['Pred']['mean'], moments['Error']['mean'],
        moments['GT']['variance'], moments['Pred']['variance'], moments['Error']['variance'],
        moments['GT']['skewness'], moments['Pred']['skewness'], moments['Error']['skewness'],
        moments['GT']['kurtosis'], moments['Pred']['kurtosis'], moments['Error']['kurtosis']
    )
    with open(os.path.join(output_dir, f'ks_moments_table_epoch{epoch:03d}_N{ntest}.md'), 'w') as f:
        f.write(f"# KS Global Ensemble Moments (Epoch {epoch}, N={ntest})\n\n")
        f.write(table)
    
    return results


def plot_1x4_statistics(u_gt, u_pr, t, x, L, tau_L, output_dir, epoch, ntest,
                        t0=None, max_tau_multiple=4.0, D_pairs=4096, D_seed=0, D_t0=None,
                        label="Sp2GNO"):
    """
    Create a compact 1x4 panel figure for publication:
      (1) Spatial Mean vs Time (GT and Pred, no uncertainty bands)
      (2) PDF of u (post-transient)
      (3) Temporal Autocorrelation at a probe location
      (4) Ensemble error vs Lyapunov time (normalized by attractor distance D)
    
    Args:
        u_gt: Ground truth array of shape (N, Nt, Nx)
        u_pr: Prediction array of shape (N, Nt, Nx)
        t: Time array of shape (Nt,)
        x: Spatial coordinate array of shape (Nx,)
        L: Domain length
        tau_L: Lyapunov time
        output_dir: Directory to save the figure
        epoch: Checkpoint epoch
        ntest: Number of test samples
        t0: Start time for post-transient window (optional)
        max_tau_multiple: Maximum t/tau_L to plot in the error panel
        D_pairs: Number of random state pairs to estimate attractor distance D
        D_seed: RNG seed for estimating D
        D_t0: Minimum time to sample attractor states for D estimation
        label: Label for the model in the error plot
    """
    plt.close("all")
    mpl.rcParams['font.family'] = ['serif']
    mpl.rcParams['font.size'] = 12
    
    N, Nt, Nx = u_gt.shape
    dt = t[1] - t[0] if len(t) > 1 else 0.1
    dx = x[1] - x[0] if len(x) > 1 else L / Nx
    
    # Create post-transient mask
    if t0 is not None:
        mask_t = t >= t0
    else:
        mask_t = np.ones(Nt, dtype=bool)
    
    # Create figure with 1 row and 4 columns
    fig, axes = plt.subplots(1, 4, figsize=(18, 4), dpi=150)
    
    # ===== Panel 1: Spatial Mean vs Time (no uncertainty bands) =====
    ax = axes[0]
    mu_gt = compute_spatial_mean_vs_time(u_gt)  # (N, Nt)
    mu_pr = compute_spatial_mean_vs_time(u_pr)
    
    mu_gt_mean = np.mean(mu_gt, axis=0)
    mu_pr_mean = np.mean(mu_pr, axis=0)
    
    ax.plot(t, mu_gt_mean, 'b-', linewidth=2, label='GT')
    ax.plot(t, mu_pr_mean, 'r--', linewidth=2, label='Pred')
    ax.set_xlabel('Time $t$')
    ax.set_ylabel(r'$\overline{\mu}(t)$')
    ax.set_title('(a) Spatial Mean vs Time')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # ===== Panel 2: PDF of u (post-transient) =====
    ax = axes[1]
    U_GT_flat = u_gt[:, mask_t, :].ravel()
    U_PR_flat = u_pr[:, mask_t, :].ravel()
    
    bins = np.linspace(min(U_GT_flat.min(), U_PR_flat.min()),
                       max(U_GT_flat.max(), U_PR_flat.max()), 100)
    
    ax.hist(U_GT_flat, bins=bins, density=True, alpha=0.5, color='blue', label='GT')
    ax.hist(U_PR_flat, bins=bins, density=True, alpha=0.5, color='red', label='Pred')
    ax.set_xlabel('$u$')
    ax.set_ylabel('PDF')
    ax.set_title('(b) PDF of $u$')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # ===== Panel 3: Temporal Autocorrelation at probe location =====
    ax = axes[2]
    probe_idx = Nx // 3  # Probe location (same as in 8-panel)
    max_lag = min(Nt // 4, 200)
    
    tau_arr_gt, C_t_gt = compute_temporal_autocorrelation(u_gt, dt, probe_idx, mask_t, max_lag)
    tau_arr_pr, C_t_pr = compute_temporal_autocorrelation(u_pr, dt, probe_idx, mask_t, max_lag)
    
    ax.plot(tau_arr_gt, C_t_gt, 'b-', linewidth=2, label='GT')
    ax.plot(tau_arr_pr, C_t_pr, 'r--', linewidth=2, label='Pred')
    ax.set_xlabel(r'$\tau$')
    ax.set_ylabel(r'$C_t(\tau)$')
    ax.set_title(f'(c) Temporal Autocorrelation (probe at $x$={x[probe_idx]:.1f})')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    
    # ===== Panel 4: Ensemble Error vs Lyapunov Time =====
    ax = axes[3]
    
    # Estimate attractor distance D
    t0_idx = 0
    if D_t0 is not None:
        t0_idx = int(np.searchsorted(t, D_t0, side="left"))
        t0_idx = max(0, min(t0_idx, u_gt.shape[1] - 1))
    
    D = estimate_attractor_distance_D(u_gt, n_pairs=D_pairs, seed=D_seed, t0_idx=t0_idx)
    err_rms = _rms_over_space(u_pr - u_gt)  # (N, Nt)
    err_mean = np.mean(err_rms, axis=0) / (D + 1e-12)
    
    x_tau = t / tau_L
    mask_tau = np.ones_like(x_tau, dtype=bool)
    if max_tau_multiple is not None:
        mask_tau = x_tau <= float(max_tau_multiple)
    
    ax.plot(x_tau[mask_tau], err_mean[mask_tau], lw=2.0, label=label)
    ax.set_xlabel(r'$t/\tau_L$')
    ax.set_ylabel(r'$\langle \|u-\hat{u}\| \rangle / D$')
    ax.set_xlim(0, np.max(x_tau[mask_tau]) if np.any(mask_tau) else np.max(x_tau))
    ymax = np.nanmax(err_mean[mask_tau]) if np.any(mask_tau) else np.nanmax(err_mean)
    if not np.isfinite(ymax):
        ymax = 1.0
    ax.set_ylim(0, ymax * 1.05)
    L_paper = L / np.pi
    ax.set_title(f'(d) Ensemble Error (N={ntest}, L={L_paper:.3g})')
    ax.grid(True, alpha=0.3, linewidth=0.8)
    #ax.legend(frameon=False, fontsize=10)
    
    plt.tight_layout()
    
    # Save figure
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, f'ks_1x4_statistics_epoch{epoch:03d}_N{ntest}.png'),
                bbox_inches='tight', dpi=300)
    plt.savefig(os.path.join(output_dir, f'ks_1x4_statistics_epoch{epoch:03d}_N{ntest}.pdf'),
                bbox_inches='tight')
    plt.close()
    
    logging.info(f"Saved 1x4 statistics figure to {output_dir}")
    
    return {'D': float(D), 'tau_L': float(tau_L)}


def plot_1x2_statistics(u_gt, u_pr, t, x, L, tau_L, output_dir, epoch, ntest,
                        t0=None, max_tau_multiple=4.0, D_pairs=4096, D_seed=0, D_t0=None,
                        label="Sp2GNO"):
    """
    Create a compact 1x2 panel figure for publication:
      (1) PDF of u (post-transient)
      (2) Ensemble error vs Lyapunov time (normalized by attractor distance D)
    
    Args:
        u_gt: Ground truth array of shape (N, Nt, Nx)
        u_pr: Prediction array of shape (N, Nt, Nx)
        t: Time array of shape (Nt,)
        x: Spatial coordinate array of shape (Nx,)
        L: Domain length
        tau_L: Lyapunov time
        output_dir: Directory to save the figure
        epoch: Checkpoint epoch
        ntest: Number of test samples
        t0: Start time for post-transient window (optional)
        max_tau_multiple: Maximum t/tau_L to plot in the error panel
        D_pairs: Number of random state pairs to estimate attractor distance D
        D_seed: RNG seed for estimating D
        D_t0: Minimum time to sample attractor states for D estimation
        label: Label for the model in the error plot
    """
    plt.close("all")
    mpl.rcParams['font.family'] = ['serif']
    mpl.rcParams['font.size'] = 12
    
    N, Nt, Nx = u_gt.shape
    dt = t[1] - t[0] if len(t) > 1 else 0.1
    
    # Create post-transient mask
    if t0 is not None:
        mask_t = t >= t0
    else:
        mask_t = np.ones(Nt, dtype=bool)
    
    # Create figure with 1 row and 2 columns
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    
    # ===== Panel 1: PDF of u (post-transient) =====
    ax = axes[0]
    U_GT_flat = u_gt[:, mask_t, :].ravel()
    U_PR_flat = u_pr[:, mask_t, :].ravel()
    
    bins = np.linspace(min(U_GT_flat.min(), U_PR_flat.min()),
                       max(U_GT_flat.max(), U_PR_flat.max()), 100)
    
    ax.hist(U_GT_flat, bins=bins, density=True, alpha=0.5, color='blue', label='GT')
    ax.hist(U_PR_flat, bins=bins, density=True, alpha=0.5, color='red', label='Pred')
    ax.set_xlabel('$u$')
    ax.set_ylabel('PDF')
    ax.set_title('(a) PDF of $u$')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # ===== Panel 2: Ensemble Error vs Lyapunov Time =====
    ax = axes[1]
    
    # Estimate attractor distance D
    t0_idx = 0
    if D_t0 is not None:
        t0_idx = int(np.searchsorted(t, D_t0, side="left"))
        t0_idx = max(0, min(t0_idx, u_gt.shape[1] - 1))
    
    D = estimate_attractor_distance_D(u_gt, n_pairs=D_pairs, seed=D_seed, t0_idx=t0_idx)
    err_rms = _rms_over_space(u_pr - u_gt)  # (N, Nt)
    err_mean = np.mean(err_rms, axis=0) / (D + 1e-12)
    
    x_tau = t / tau_L
    mask_tau = np.ones_like(x_tau, dtype=bool)
    if max_tau_multiple is not None:
        mask_tau = x_tau <= float(max_tau_multiple)
    
    ax.plot(x_tau[mask_tau], err_mean[mask_tau], lw=2.0, label=label)
    ax.set_xlabel(r'$t/\tau_L$')
    ax.set_ylabel(r'$\langle \|u-\hat{u}\| \rangle / D$')
    ax.set_xlim(0, np.max(x_tau[mask_tau]) if np.any(mask_tau) else np.max(x_tau))
    ymax = np.nanmax(err_mean[mask_tau]) if np.any(mask_tau) else np.nanmax(err_mean)
    if not np.isfinite(ymax):
        ymax = 1.0
    ax.set_ylim(0, ymax * 1.05)
    L_paper = L / np.pi
    ax.set_title(f'(b) Ensemble Error (N={ntest}, L={L_paper:.3g})')
    ax.grid(True, alpha=0.3, linewidth=0.8)
    ax.legend(frameon=False, fontsize=10)
    
    plt.tight_layout()
    
    # Save figure
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, f'ks_1x2_statistics_epoch{epoch:03d}_N{ntest}.png'),
                bbox_inches='tight', dpi=300)
    plt.savefig(os.path.join(output_dir, f'ks_1x2_statistics_epoch{epoch:03d}_N{ntest}.pdf'),
                bbox_inches='tight')
    plt.close()
    
    logging.info(f"Saved 1x2 statistics figure to {output_dir}")
    
    return {'D': float(D), 'tau_L': float(tau_L)}
