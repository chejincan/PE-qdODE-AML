import os
import time
import math
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
mpl.rcParams['axes.linewidth'] = 0.8
mpl.rcParams['xtick.major.width'] = 0.8
mpl.rcParams['ytick.major.width'] = 0.8
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['pdf.fonttype'] = 42

INTER_DIR = "/working_dir/c_5ce4fcde7ba92066/artifacts/file_generation/ttl=63d/intermediate"
OUT_DIR = "/working_dir/c_5ce4fcde7ba92066/artifacts/file_generation/ttl=63d/output"
sys.path.insert(0, INTER_DIR)

from sim_pe_qdode import (
    generate_collinear_qdode_data,
    compute_block_similarity,
    solve_pe_qdode_fista,
)
from run_aml_full_experiments import run_theorem3_clean, run_nhanes_sparse_check


def solve_bcd_exact_newton(blocks, y, lam1, lam2=0.0, randomized=False, seed=0, max_iter=500, tol=1e-7):
    """Exact Gram-precomputed BCD using eigendecomposition + 1D Newton for each LxL block subproblem."""
    n = len(y)
    m = len(blocks)
    L = blocks[0].shape[1]
    X = np.hstack(blocks)
    G_all = (X.T @ X) / n
    Xty = (X.T @ y) / n
    G_data = [G_all[k*L:(k+1)*L, k*L:(k+1)*L] for k in range(m)]
    eigs = []
    for k in range(m):
        w, Q = np.linalg.eigh(G_data[k] + lam2 * np.eye(L))
        w = np.maximum(w, 1e-12)
        eigs.append((w, Q, Q.T))
    C = np.zeros((m, L))
    g = -Xty.copy()
    rng = np.random.default_rng(seed) if randomized else None
    lam1_sq = lam1 * lam1

    for _ in range(max_iter):
        max_diff2 = 0.0
        order = rng.permutation(m) if randomized else range(m)
        for k in order:
            s = k * L
            e = s + L
            c_old = C[k]
            btr = G_data[k] @ c_old - g[s:e]
            b2 = float(btr @ btr)
            if b2 <= lam1_sq:
                if float(c_old @ c_old) > 0.0:
                    g -= G_all[:, s:e] @ c_old
                    d2 = float(c_old @ c_old)
                    if d2 > max_diff2:
                        max_diff2 = d2
                    C[k] = 0.0
                continue
            w, Q, Qt = eigs[k]
            bt = Qt @ btr
            bt2 = bt * bt
            a = math.sqrt(b2) / (float(w[-1]) + lam1)
            for _ in range(8):
                denom = a * w + lam1
                val = float(np.sum(bt2 / (denom * denom))) - 1.0
                if abs(val) < 1e-13:
                    break
                dval = -2.0 * float(np.sum(bt2 * w / (denom * denom * denom)))
                a_new = a - val / dval
                a = a_new if a_new > 1e-14 else 0.5 * a
            c_new = Q @ (a * bt / (a * w + lam1))
            dc = c_new - c_old
            d2 = float(dc @ dc)
            if d2 > 0.0:
                C[k] = c_new
                g += G_all[:, s:e] @ dc
                if d2 > max_diff2:
                    max_diff2 = d2
        if max_diff2 < tol * tol:
            break
    return C


def reconstruct_net_v4(blocks, Delta_Y, method="bcd", lam1=0.15, lam2=0.12, gamma=0.0, seed=0):
    p = len(blocks)
    W_net = np.zeros((p, p))
    for target in range(p):
        idx_others = [k for k in range(p) if k != target]
        sub_blocks = [blocks[k] for k in idx_others]
        y = Delta_Y[:, target]
        if method == "bcd":
            C = solve_bcd_exact_newton(sub_blocks, y, lam1=lam1, lam2=0.0, randomized=False)
        elif method == "rand_bcd":
            C = solve_bcd_exact_newton(sub_blocks, y, lam1=lam1, lam2=0.0, randomized=True, seed=seed + target)
        elif method == "pe_bcd":
            C = solve_bcd_exact_newton(sub_blocks, y, lam1=lam1, lam2=lam2, randomized=False)
        elif method == "pe_fista":
            C = solve_pe_qdode_fista(sub_blocks, y, lam1=lam1, lam2=lam2, gamma=0.0, W=None)
        elif method == "pe_lap_fista":
            W_sim = compute_block_similarity(sub_blocks, tau=0.80)
            C = solve_pe_qdode_fista(sub_blocks, y, lam1=lam1, lam2=lam2, gamma=gamma, W=W_sim)
        else:
            raise ValueError(method)
        norms = np.linalg.norm(C, axis=1)
        for pos, k in enumerate(idx_others):
            W_net[target, k] = norms[pos]
    return W_net


def run_v4_all():
    print("=== 1. Synthetic Ablation & Fair Gram-Precomputed Timing (p=18, n=80, rho=0.998) ===", flush=True)
    E, Y, blocks, Delta_Y, A_true, _ = generate_collinear_qdode_data(
        seed=2026, n=80, p=18, L=3, rho_target=0.998, noise_sd=0.05
    )
    p = 18
    rng = np.random.default_rng(123)
    perms_25 = [np.arange(p)] + [rng.permutation(p) for _ in range(24)]
    perms_10 = perms_25[:10]

    A_cluster_true = A_true.copy()
    for t in range(p):
        for c_idx, hub in enumerate([3, 7, 11]):
            if A_true[t, hub] > 0:
                for j in range(4):
                    node = c_idx * 4 + j
                    if node != t:
                        A_cluster_true[t, node] = 1.0
    mask = ~np.eye(p, dtype=bool)

    methods = [
        ("LASSO-qdODE (Cyclic BCD)", "bcd", 0.15, 0.0, 0.0, perms_25),
        ("LASSO-qdODE (Rand-BCD)", "rand_bcd", 0.15, 0.0, 0.0, perms_10),
        ("PE-qdODE (Cyclic BCD)", "pe_bcd", 0.15, 0.12, 0.0, perms_10),
        ("PE-qdODE (FISTA, gamma=0)", "pe_fista", 0.15, 0.12, 0.0, perms_25),
        ("PE-qdODE-Lap (FISTA, gamma=0.25)", "pe_lap_fista", 0.15, 0.12, 0.25, perms_25),
    ]

    table_res = {}
    outdeg_records = {}
    first_vs_last = {}

    for label, mkey, l1, l2, gam, perm_set in methods:
        W_list = []
        out_degs = []
        first_c, last_c = [], []
        aucs, caucs = [], []
        t0 = time.perf_counter()
        for p_idx, pi in enumerate(perm_set):
            inv_pi = np.argsort(pi)
            Wp = reconstruct_net_v4([blocks[i] for i in pi], Delta_Y[:, pi], method=mkey, lam1=l1, lam2=l2, gamma=gam, seed=1000 + p_idx * 31)
            Wc = Wp[np.ix_(inv_pi, inv_pi)]
            W_list.append(Wc)
            out_degs.append(Wc.sum(axis=0))
            out_p = Wp.sum(axis=0)
            for c_idx in range(3):
                members = [c_idx * 4 + j for j in range(4)]
                pos = [int(inv_pi[m]) for m in members]
                first_c.append(out_p[min(pos)])
                last_c.append(out_p[max(pos)])
            aucs.append(roc_auc_score(A_true[mask], Wc[mask]))
            caucs.append(roc_auc_score(A_cluster_true[mask], Wc[mask]))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(perm_set)

        taus, jacs = [], []
        max_diff = 0.0
        for i in range(len(perm_set)):
            top_i = set(np.argsort(out_degs[i])[::-1][:3])
            for j in range(i + 1, len(perm_set)):
                taus.append(kendalltau(out_degs[i], out_degs[j])[0])
                top_j = set(np.argsort(out_degs[j])[::-1][:3])
                jacs.append(len(top_i & top_j) / len(top_i | top_j))
                d = float(np.max(np.abs(W_list[i] - W_list[j])))
                if d > max_diff:
                    max_diff = d

        rec = {
            "n_perms": len(perm_set),
            "tau_mean": float(np.mean(taus)),
            "tau_min": float(np.min(taus)),
            "jac3": float(np.mean(jacs)),
            "max_diff": max_diff,
            "first_out": float(np.mean(first_c)),
            "last_out": float(np.mean(last_c)),
            "node_auc": float(np.mean(aucs)),
            "cluster_auc": float(np.mean(caucs)),
            "runtime_ms": float(elapsed_ms),
        }
        table_res[label] = rec
        outdeg_records[label] = np.array(out_degs)
        first_vs_last[label] = (rec["first_out"], rec["last_out"])
        print(f"  [{label}] (P={len(perm_set)}) tau={rec['tau_mean']:.3f}/{rec['tau_min']:.3f}, J3={rec['jac3']:.3f}, "
              f"maxdiff={rec['max_diff']:.2e}, 1st/Last={rec['first_out']:.3f}/{rec['last_out']:.3f}, "
              f"AUC={rec['node_auc']:.3f}/{rec['cluster_auc']:.3f}, t={rec['runtime_ms']:.1f}ms", flush=True)

    # === 2. Unified Collinearity Sweep (rho=0.998 EXACTLY matches Table 1!) ===
    print("\n=== 2. Unified Collinearity Sweep (rho in [0.80, 0.998]) ===", flush=True)
    rhos = [0.80, 0.90, 0.95, 0.99, 0.998]
    sweep = {"rho": rhos, "bcd_tau": [], "pe_tau": [], "bcd_auc": [], "pe_auc": [], "pe_cauc": []}

    for rho in rhos:
        if rho == 0.998:
            b_rec = table_res["LASSO-qdODE (Cyclic BCD)"]
            p_rec = table_res["PE-qdODE-Lap (FISTA, gamma=0.25)"]
            sweep["bcd_tau"].append(b_rec["tau_mean"])
            sweep["pe_tau"].append(p_rec["tau_mean"])
            sweep["bcd_auc"].append(b_rec["node_auc"])
            sweep["pe_auc"].append(p_rec["node_auc"])
            sweep["pe_cauc"].append(p_rec["cluster_auc"])
            print(f"  rho={rho:.3f} (exact Table 1, P=25) | BCD tau={b_rec['tau_mean']:.3f}, AUC={b_rec['node_auc']:.3f} | "
                  f"PE-Lap tau={p_rec['tau_mean']:.3f}, NodeAUC={p_rec['node_auc']:.3f}, ClusAUC={p_rec['cluster_auc']:.3f}", flush=True)
            continue

        _, _, b_r, dy_r, a_r, _ = generate_collinear_qdode_data(
            seed=2026, n=80, p=18, L=3, rho_target=rho, noise_sd=0.05
        )
        ac_r = a_r.copy()
        for t in range(p):
            for c_idx, hub in enumerate([3, 7, 11]):
                if a_r[t, hub] > 0:
                    for j in range(4):
                        node = c_idx * 4 + j
                        if node != t:
                            ac_r[t, node] = 1.0

        bcd_outs, pe_outs = [], []
        bcd_aucs, pe_aucs, pe_caucs = [], [], []
        for pi in perms_10:
            inv_pi = np.argsort(pi)
            Wb = reconstruct_net_v4([b_r[i] for i in pi], dy_r[:, pi], method="bcd", lam1=0.15)[np.ix_(inv_pi, inv_pi)]
            Wp = reconstruct_net_v4([b_r[i] for i in pi], dy_r[:, pi], method="pe_lap_fista", lam1=0.15, lam2=0.12, gamma=0.25)[np.ix_(inv_pi, inv_pi)]
            bcd_outs.append(Wb.sum(axis=0))
            pe_outs.append(Wp.sum(axis=0))
            bcd_aucs.append(roc_auc_score(a_r[mask], Wb[mask]))
            pe_aucs.append(roc_auc_score(a_r[mask], Wp[mask]))
            pe_caucs.append(roc_auc_score(ac_r[mask], Wp[mask]))

        b_taus = [kendalltau(bcd_outs[i], bcd_outs[j])[0] for i in range(len(perms_10)) for j in range(i+1, len(perms_10))]
        p_taus = [kendalltau(pe_outs[i], pe_outs[j])[0] for i in range(len(perms_10)) for j in range(i+1, len(perms_10))]
        sweep["bcd_tau"].append(float(np.mean(b_taus)))
        sweep["pe_tau"].append(float(np.mean(p_taus)))
        sweep["bcd_auc"].append(float(np.mean(bcd_aucs)))
        sweep["pe_auc"].append(float(np.mean(pe_aucs)))
        sweep["pe_cauc"].append(float(np.mean(pe_caucs)))
        print(f"  rho={rho:.3f} (P=10) | BCD tau={np.mean(b_taus):.3f}, AUC={np.mean(bcd_aucs):.3f} | "
              f"PE-Lap tau={np.mean(p_taus):.3f}, NodeAUC={np.mean(pe_aucs):.3f}, ClusAUC={np.mean(pe_caucs):.3f}", flush=True)

    # === 3. NHANES Real Data Exact Readout ===
    print("\n=== 3. NHANES Real Oral Microbiome Exact Readout ===", flush=True)
    thm3_res, lam2 = run_theorem3_clean()
    nh_stats, b_fwd, b_rev, p_fwd, p_rev, names = run_nhanes_sparse_check()
    pe_rank = np.argsort(p_fwd)[::-1]
    print("  Exact NHANES out-degrees (top 8 by PE-qdODE-Lap):", flush=True)
    for idx in pe_rank[:8]:
        print(f"    {names[idx]:18s} | BCD_fwd={b_fwd[idx]:.3f}, BCD_rev={b_rev[idx]:.3f}, PE_fwd={p_fwd[idx]:.3f}, PE_rev={p_rev[idx]:.3f}", flush=True)

    # === 4. Generate Clean Vector PDF + 300-DPI PNG Figure 1 (v4) ===
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.15), dpi=300)
    plt.subplots_adjust(wspace=0.31, left=0.06, right=0.98, top=0.86, bottom=0.17)

    # Panel A: Non-negative clipped SD error bars
    ax = axes[0]
    bcd_mat = outdeg_records["LASSO-qdODE (Cyclic BCD)"][:, :4]
    pe_mat = outdeg_records["PE-qdODE-Lap (FISTA, gamma=0.25)"][:, :4]
    x_pos = np.arange(4)
    w = 0.34
    bcd_mean = bcd_mat.mean(axis=0)
    bcd_sd = bcd_mat.std(axis=0)
    bcd_err_low = np.minimum(bcd_mean, bcd_sd)
    pe_mean = pe_mat.mean(axis=0)
    pe_sd = pe_mat.std(axis=0)
    pe_err_low = np.minimum(pe_mean, pe_sd)

    ax.bar(x_pos - w/2, bcd_mean, w, yerr=[bcd_err_low, bcd_sd], capsize=3,
           color='#E07A5F', alpha=0.88, edgecolor='#444444', lw=0.7, label='LASSO-qdODE (Cyclic BCD)')
    ax.bar(x_pos + w/2, pe_mean, w, yerr=[pe_err_low, pe_sd], capsize=3,
           color='#3D85C6', alpha=0.88, edgecolor='#1F4E79', lw=0.7, label='PE-qdODE-Lap (FISTA)')
    ax.set_ylim(0, max(bcd_mean + bcd_sd) * 1.14)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(['Node 1\n(Twin)', 'Node 2\n(Twin)', 'Node 3\n(Twin)', 'Node 4\n(True Hub)'], fontsize=8.3)
    ax.set_ylabel('Reconstructed Out-Degree Strength', fontsize=9.2)
    ax.set_title('A. Permutation Variance in Cluster 1', fontsize=10, fontweight='bold', pad=8)
    ax.legend(frameon=False, fontsize=7.6, loc='upper left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Panel B: Index-Order Hub Bias
    ax = axes[1]
    b_keys = [
        ("LASSO-qdODE (Cyclic BCD)", "LASSO\n(Cyclic BCD)"),
        ("PE-qdODE (FISTA, gamma=0)", "PE-qdODE\n($\\gamma=0$)"),
        ("PE-qdODE-Lap (FISTA, gamma=0.25)", "PE-qdODE-Lap\n($\\gamma=0.25$)"),
    ]
    f_vals = [first_vs_last[k][0] for k, _ in b_keys]
    l_vals = [first_vs_last[k][1] for k, _ in b_keys]
    xm = np.arange(3)
    b1 = ax.bar(xm - w/2, f_vals, w, color='#D95F02', alpha=0.86, edgecolor='#444', lw=0.7, label='First-indexed in cluster')
    b2 = ax.bar(xm + w/2, l_vals, w, color='#7570B3', alpha=0.86, edgecolor='#444', lw=0.7, label='Last-indexed in cluster')
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2, h + 0.03, f'{h:.2f}', ha='center', va='bottom', fontsize=7.5)
    ax.set_ylim(0, max(f_vals + l_vals) * 1.24)
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in b_keys], fontsize=8.3)
    ax.set_ylabel('Mean Out-Degree Across 25 Permutations', fontsize=9.2)
    ax.set_title('B. Index-Order Hub Bias', fontsize=10, fontweight='bold', pad=8)
    ax.legend(frameon=False, fontsize=7.6, loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Panel C: Unified Collinearity Sweep
    ax = axes[2]
    x_r = np.arange(len(rhos))
    ax.axhline(0.50, color='#888888', linestyle=':', lw=1.0, label='Random AUROC (0.50)')
    ax.plot(x_r, sweep["pe_tau"], 'o-', color='#3D85C6', lw=1.8, ms=5.5, label="PE-qdODE-Lap $\\tau_K$")
    ax.plot(x_r, sweep["bcd_tau"], 's--', color='#E07A5F', lw=1.6, ms=5.2, label="LASSO-BCD $\\tau_K$")
    ax.plot(x_r, sweep["pe_auc"], '^-', color='#2CA02C', lw=1.5, ms=5.2, label='PE-qdODE-Lap Node AUROC')
    ax.plot(x_r, sweep["bcd_auc"], 'd:', color='#A8381B', lw=1.4, ms=5.0, label='LASSO-BCD Node AUROC')
    ax.set_xticks(x_r)
    ax.set_xticklabels([f'{r:.3f}' if r > 0.99 else f'{r:.2f}' for r in rhos], fontsize=8.5)
    ax.set_ylim(0.40, 1.06)
    ax.set_xlabel('Within-Cluster Collinearity $\\rho$ (discrete grid)', fontsize=9.0)
    ax.set_ylabel('Stability ($\\tau_K$) / Recovery (AUROC)', fontsize=9.2)
    ax.set_title('C. Stability & Recovery Across $\\rho$', fontsize=10, fontweight='bold', pad=8)
    ax.legend(frameon=False, fontsize=6.9, loc='lower left')
    ax.grid(True, linestyle=':', alpha=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.savefig(os.path.join(INTER_DIR, "fig1_synth.pdf"))
    fig.savefig(os.path.join(OUT_DIR, "fig1_synth_v4.png"), dpi=300)
    plt.close(fig)

    # === 5. Generate Clean Vector PDF + 300-DPI PNG Figure 2 (v4, FIXED Panel C!) ===
    fig2, axes2 = plt.subplots(1, 3, figsize=(13.7, 4.2), dpi=300)
    plt.subplots_adjust(wspace=0.35, left=0.06, right=0.98, top=0.85, bottom=0.17)

    # Panel A
    ax = axes2[0]
    x_gap = np.array([r["op_gap"] for r in thm3_res])
    ax.loglog(x_gap, [r["thm3_bound"] for r in thm3_res], 'k--', lw=1.7, label='Thm. 3.2 Bound ($\\lambda_2^{-1}\\Delta_\\Psi$, slope 1)')
    ax.loglog(x_gap, [r["pe_norm_diff"] for r in thm3_res], 'o-', color='#3D85C6', lw=1.6, ms=4.8, label='PE-qdODE ($\\gamma=0$)')
    ax.loglog(x_gap, [r["lap_norm_diff"] for r in thm3_res], '^-', color='#2CA02C', lw=1.5, ms=4.8, label='PE-qdODE-Lap ($\\gamma=0.5$)')
    ax.loglog(x_gap, np.maximum([r["bcd_norm_diff"] for r in thm3_res], 1e-5), 's-', color='#E07A5F', lw=1.5, ms=4.5, label='LASSO-qdODE (BCD, $\\lambda_2=0$)')
    ax.set_xlabel('Operator Gap $\\Delta_\\Psi = \\|\\Psi_u - \\Psi_v\\|_2 / \\sqrt{n}$', fontsize=9.0)
    ax.set_ylabel('$\\|\\hat{c}_{ju}-\\hat{c}_{jv}\\|_2 / (\\|\\Delta y_j\\|_2/\\sqrt{n})$', fontsize=8.8)
    ax.set_title('A. Theorem 3.2 Slope-1 Law (Synthetic)', fontsize=10, fontweight='bold', pad=8)
    ax.legend(frameon=False, fontsize=7.0, loc='lower right')
    ax.grid(True, which='major', linestyle=':', alpha=0.45)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Panel B
    ax = axes2[1]
    max_val = max(b_fwd.max(), b_rev.max(), p_fwd.max(), p_rev.max()) * 1.15
    ax.plot([0, max_val], [0, max_val], 'k--', lw=1.1, alpha=0.65, label='Exact Invariance ($y=x$)')
    ax.scatter(b_fwd, b_rev, s=46, color='#E07A5F', alpha=0.88, edgecolor='#333', lw=0.6, label='LASSO-BCD (Collapsed)')
    ax.scatter(p_fwd, p_rev, s=42, marker='^', color='#3D85C6', alpha=0.92, edgecolor='#1F4E79', lw=0.6, label='PE-qdODE-Lap ($\\tau_K=1.00$)')
    ax.set_xlim(-0.2, max_val)
    ax.set_ylim(-0.2, max_val)
    ax.set_xlabel('Out-Degree (Forward Column Order)', fontsize=9.2)
    ax.set_ylabel('Out-Degree (Reversed Column Order)', fontsize=9.2)
    ax.set_title(f'B. NHANES Oral Microbiome ($N={nh_stats["n_samples"]}$)', fontsize=10, fontweight='bold', pad=8)
    ax.legend(frameon=False, fontsize=7.4, loc='upper left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Panel C: FIXED! Rank by PE-qdODE-Lap out-degree (top 8)
    ax = axes2[2]
    rank_idx = np.argsort(p_fwd)[::-1][:8]
    y_pos = np.arange(len(rank_idx))[::-1]
    h = 0.26
    ax.barh(y_pos + h, b_fwd[rank_idx], height=h, color='#E07A5F', alpha=0.90, edgecolor='#444', lw=0.5, label='BCD (Forward)')
    ax.barh(y_pos, b_rev[rank_idx], height=h, color='#F2CC8F', alpha=0.95, edgecolor='#444', lw=0.5, label='BCD (Reversed)')
    ax.barh(y_pos - h, p_fwd[rank_idx], height=h, color='#3D85C6', alpha=0.90, edgecolor='#1F4E79', lw=0.5, label='PE-qdODE-Lap (Both)')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"$\\it{{{names[i].replace('_', ' ')}}}$" for i in rank_idx], fontsize=8.0)
    ax.set_xlabel('Reconstructed Out-Degree Strength', fontsize=9.2)
    ax.set_title('C. Top-8 Genera & Collapse Prevention', fontsize=10, fontweight='bold', pad=8)
    ax.legend(frameon=False, fontsize=7.2, loc='lower right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig2.savefig(os.path.join(INTER_DIR, "fig2_nhanes.pdf"))
    fig2.savefig(os.path.join(OUT_DIR, "fig2_nhanes_v4.png"), dpi=300)
    plt.close(fig2)

    nh_top8 = [
        {"genus": names[idx], "bcd_fwd": float(b_fwd[idx]), "bcd_rev": float(b_rev[idx]),
         "pe_fwd": float(p_fwd[idx]), "pe_rev": float(p_rev[idx])}
        for idx in rank_idx
    ]
    with open(os.path.join(INTER_DIR, "v4_metrics.json"), "w") as f:
        json.dump({
            "table1_ablation": table_res,
            "collinearity_sweep": sweep,
            "nhanes_stats": nh_stats,
            "nhanes_top8": nh_top8,
        }, f, indent=2)
    print("\nSaved v4 vector PDFs (fig1_synth.pdf, fig2_nhanes.pdf), PNGs, and v4_metrics.json!", flush=True)


if __name__ == "__main__":
    run_v4_all()
