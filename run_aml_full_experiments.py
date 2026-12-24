import os
import json
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
mpl.rcParams['axes.linewidth'] = 0.8
mpl.rcParams['xtick.major.width'] = 0.8
mpl.rcParams['ytick.major.width'] = 0.8
mpl.rcParams['mathtext.fontset'] = 'stix'

INTER_DIR = "/working_dir/c_5ce4fcde7ba92066/artifacts/file_generation/ttl=63d/intermediate"
OUT_DIR = "/working_dir/c_5ce4fcde7ba92066/artifacts/file_generation/ttl=63d/output"
os.makedirs(OUT_DIR, exist_ok=True)


def legendre_basis(x, L=3):
    x_min, x_max = np.min(x), np.max(x)
    u = np.zeros_like(x) if (x_max - x_min < 1e-12) else (2.0 * (x - x_min) / (x_max - x_min) - 1.0)
    cols = []
    if L >= 1:
        cols.append(u)
    if L >= 2:
        cols.append(0.5 * (3.0 * u**2 - 1.0))
    if L >= 3:
        cols.append(0.5 * (5.0 * u**3 - 3.0 * u))
    return np.column_stack(cols[:L])


def build_integral_blocks(E, Y, L=3):
    n, p = Y.shape
    dE = np.diff(E)
    blocks = []
    for k in range(p):
        Phi = legendre_basis(Y[:, k], L=L)
        Psi = np.zeros_like(Phi)
        Psi[1:, :] = np.cumsum(0.5 * (Phi[:-1, :] + Phi[1:, :]) * dE[:, None], axis=0)
        Psi = Psi - Psi.mean(axis=0, keepdims=True)
        col_norms = np.linalg.norm(Psi, axis=0, keepdims=True)
        col_norms = np.where(col_norms < 1e-12, 1.0, col_norms)
        Psi = Psi * (np.sqrt(n) / col_norms)
        blocks.append(Psi)
    return blocks


def group_soft_threshold(v, thresh):
    norm_v = np.linalg.norm(v)
    if norm_v <= thresh or norm_v < 1e-15:
        return np.zeros_like(v)
    return (1.0 - thresh / norm_v) * v


def solve_group_lasso_bcd(blocks, y, lam1, max_iter=500, tol=1e-7):
    n = len(y)
    m = len(blocks)
    L = blocks[0].shape[1]
    C = np.zeros((m, L))
    Gk = [(B.T @ B) / n for B in blocks]
    Lk = [np.linalg.norm(G, ord=2) for G in Gk]
    r = y.copy()
    for _ in range(max_iter):
        max_diff = 0.0
        for k in range(m):
            B = blocks[k]
            c_old = C[k].copy()
            if np.any(c_old != 0.0):
                r = r + B @ c_old
            btr = (B.T @ r) / n
            if np.linalg.norm(btr) <= lam1:
                c_new = np.zeros(L)
            else:
                c_new = c_old.copy()
                G = Gk[k]
                step = 1.0 / (Lk[k] + 1e-12)
                for _in in range(40):
                    grad = G @ c_new - btr
                    c_next = group_soft_threshold(c_new - step * grad, step * lam1)
                    if np.linalg.norm(c_next - c_new) < 1e-9:
                        c_new = c_next
                        break
                    c_new = c_next
            if np.any(c_new != 0.0):
                r = r - B @ c_new
            C[k] = c_new
            diff = np.linalg.norm(c_new - c_old)
            if diff > max_diff:
                max_diff = diff
        if max_diff < tol:
            break
    return C


def compute_block_similarity(blocks, tau=0.80):
    m = len(blocks)
    n, L = blocks[0].shape
    W = np.zeros((m, m))
    for u in range(m):
        for v in range(u + 1, m):
            cos_sim = np.sum(blocks[u] * blocks[v]) / (n * L)
            if cos_sim > tau:
                w = ((cos_sim - tau) / (1.0 - tau)) ** 2
                W[u, v] = w
                W[v, u] = w
    return W


def solve_pe_qdode_fista(blocks, y, lam1, lam2, gamma=0.0, W=None, max_iter=2000, tol=1e-10):
    n = len(y)
    m = len(blocks)
    L = blocks[0].shape[1]
    X = np.hstack(blocks)
    G_all = (X.T @ X) / n
    Xty = (X.T @ y) / n

    L_smooth = np.linalg.norm(G_all, ord=2) + lam2
    if gamma > 0.0 and W is not None:
        Lap = np.diag(W.sum(axis=1)) - W
        L_smooth += gamma * np.linalg.norm(Lap, ord=2)
    else:
        Lap = None

    step = 1.0 / (L_smooth + 1e-12)
    C = np.zeros((m, L))
    Z = np.zeros((m, L))
    t = 1.0
    for _ in range(max_iter):
        grad_data = (G_all @ Z.reshape(-1) - Xty).reshape(m, L)
        grad = grad_data + lam2 * Z
        if gamma > 0.0 and Lap is not None:
            grad = grad + gamma * (Lap @ Z)
        U = Z - step * grad
        norms = np.linalg.norm(U, axis=1, keepdims=True)
        scale = np.maximum(0.0, 1.0 - (step * lam1) / np.maximum(norms, 1e-15))
        C_new = U * scale
        diff = np.linalg.norm(C_new - C)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        if np.sum((Z - C_new) * (C_new - C)) > 0:
            t_new = 1.0
            Z = C_new.copy()
        else:
            Z = C_new + ((t - 1.0) / t_new) * (C_new - C)
        C = C_new
        t = t_new
        if diff < tol:
            break
    return C


def reconstruct_network(blocks, Delta_Y, method="bcd", lam1=0.25, lam2=0.15, gamma=0.0):
    p = len(blocks)
    W_net = np.zeros((p, p))
    for target in range(p):
        idx_others = [k for k in range(p) if k != target]
        sub_blocks = [blocks[k] for k in idx_others]
        y = Delta_Y[:, target]
        if method == "bcd":
            C = solve_group_lasso_bcd(sub_blocks, y, lam1=lam1)
        elif method == "pe_lap":
            W_sim = compute_block_similarity(sub_blocks, tau=0.80)
            C = solve_pe_qdode_fista(sub_blocks, y, lam1=lam1, lam2=lam2, gamma=gamma, W=W_sim)
        norms = np.linalg.norm(C, axis=1)
        for pos, k in enumerate(idx_others):
            W_net[target, k] = norms[pos]
    return W_net


def run_theorem3_clean():
    rng = np.random.default_rng(2026)
    n, L = 80, 3
    E = np.linspace(1.0, 10.0, n)
    base = (E / 5.0) ** 1.35
    base = (base - base.mean()) / base.std()
    pert_u = np.convolve(rng.normal(0, 1, size=n), np.ones(3)/3.0, mode='same')
    pert_v = np.convolve(rng.normal(0, 1, size=n), np.ones(3)/3.0, mode='same')
    pert_u = (pert_u - pert_u.mean()) / pert_u.std()
    pert_v = (pert_v - pert_v.mean()) / pert_v.std()

    bg_funcs = [np.log(E), np.sin(0.6*E), np.cos(0.5*E),
                1.0/(1.0+np.exp(-(E-5.5))), np.sqrt(E)*np.sin(0.35*E), np.exp(-0.25*E)]
    Y_bg = np.column_stack([(f - f.mean())/f.std() for f in bg_funcs])
    blocks_bg = build_integral_blocks(E, Y_bg, L=L)
    b_base = build_integral_blocks(E, base[:, None], L=L)[0]
    y_vec = b_base @ np.array([1.1, -0.7, 0.5]) + blocks_bg[0] @ np.array([0.4, 0.3, -0.2]) + 0.05 * rng.normal(0, 1, size=n)
    y_vec = y_vec - y_vec.mean()
    y_scale = np.linalg.norm(y_vec) / np.sqrt(n)

    # Clean monotone range of eps up to 0.15 so op_gap increases strictly monotonically
    eps_grid = np.logspace(-3.0, -0.8, 10)
    lam1, lam2 = 0.12, 0.25
    results = []
    for eps in eps_grid:
        Y_pair = np.column_stack([base + eps * pert_u, base + eps * pert_v])
        b_pair = build_integral_blocks(E, Y_pair, L=L)
        sub_b = b_pair + blocks_bg
        C_pe = solve_pe_qdode_fista(sub_b, y_vec, lam1=lam1, lam2=lam2, gamma=0.0)
        C_lap = solve_pe_qdode_fista(sub_b, y_vec, lam1=lam1, lam2=lam2, gamma=0.5,
                                     W=compute_block_similarity(sub_b, tau=0.80))
        C_bcd = solve_group_lasso_bcd(sub_b, y_vec, lam1=lam1)

        op_gap = float(np.linalg.norm(b_pair[0] - b_pair[1], ord=2) / np.sqrt(n))
        results.append({
            "op_gap": op_gap,
            "pe_norm_diff": float(np.linalg.norm(C_pe[0] - C_pe[1]) / y_scale),
            "lap_norm_diff": float(np.linalg.norm(C_lap[0] - C_lap[1]) / y_scale),
            "bcd_norm_diff": float(np.linalg.norm(C_bcd[0] - C_bcd[1]) / y_scale),
            "thm3_bound": float(op_gap / lam2),
        })
    results.sort(key=lambda d: d["op_gap"])
    return results, lam2


def run_nhanes_sparse_check():
    cnt_path = os.path.join(INTER_DIR, "nhanes", "dada2rb-genus-count.txt")
    tax_path = os.path.join(INTER_DIR, "nhanes", "dada2rb-taxonomy-annotate.txt")
    tax_df = pd.read_csv(tax_path, sep="\t")
    tax_map = {str(r.iloc[0]).strip(): str(r.iloc[1]).strip().split(";")[-1].strip() for _, r in tax_df.iterrows()}

    df = pd.read_csv(cnt_path, sep="\t")
    X_raw = df.iloc[:, 1:]
    X_raw = X_raw.loc[X_raw.sum(axis=1) >= 10000].copy()
    X_rel = X_raw.div(X_raw.sum(axis=1), axis=0)
    mean_rel = X_rel.mean(axis=0).sort_values(ascending=False)

    selected_cols, selected_names, seen = [], [], set()
    for col in mean_rel.index:
        gname = tax_map.get(col, col)
        if any(b in gname.lower() for b in ["unclassified", "uncultured", "incertae", "unknown", "na"]) or gname in seen:
            continue
        selected_cols.append(col)
        selected_names.append(gname)
        seen.add(gname)
        if len(selected_cols) == 20:
            break

    Y_sub = np.log1p(X_raw[selected_cols].values.astype(float))
    E_raw = Y_sub.sum(axis=1)
    order_E = np.argsort(E_raw)
    splits = np.array_split(np.arange(len(E_raw)), 60)
    E_bin = np.array([E_raw[order_E][idx].mean() for idx in splits])
    Y_bin = np.vstack([Y_sub[order_E][idx].mean(axis=0) for idx in splits])

    # Standard idopNetwork L=1 (or L=2) integral blocks in sparse regime (lam1=0.35)
    # Test L=2 (linear + quadratic allometric response) which is standard in idopNetwork
    blocks = build_integral_blocks(E_bin, Y_bin, L=2)
    Delta_Y = Y_bin - Y_bin[0:1, :]
    Delta_Y = (Delta_Y - Delta_Y.mean(axis=0, keepdims=True)) / (Delta_Y.std(axis=0, keepdims=True) + 1e-12)

    p = len(selected_names)
    rev_idx = np.arange(p)[::-1]
    inv_rev = np.argsort(rev_idx)

    # Sparse penalty regime (typical idopNetwork sparsity: ~2-5 regulators per node)
    lam1, lam2, gamma = 0.45, 0.15, 0.25
    W_bcd_fwd = reconstruct_network(blocks, Delta_Y, method="bcd", lam1=lam1)
    W_bcd_rev = reconstruct_network([blocks[i] for i in rev_idx], Delta_Y[:, rev_idx], method="bcd", lam1=lam1)[np.ix_(inv_rev, inv_rev)]
    W_pe_fwd = reconstruct_network(blocks, Delta_Y, method="pe_lap", lam1=lam1, lam2=lam2, gamma=gamma)
    W_pe_rev = reconstruct_network([blocks[i] for i in rev_idx], Delta_Y[:, rev_idx], method="pe_lap", lam1=lam1, lam2=lam2, gamma=gamma)[np.ix_(inv_rev, inv_rev)]

    out_bcd_fwd, out_bcd_rev = W_bcd_fwd.sum(axis=0), W_bcd_rev.sum(axis=0)
    out_pe_fwd, out_pe_rev = W_pe_fwd.sum(axis=0), W_pe_rev.sum(axis=0)

    tau_bcd, _ = kendalltau(out_bcd_fwd, out_bcd_rev)
    tau_pe, _ = kendalltau(out_pe_fwd, out_pe_rev)
    top5_bcd_fwd = [selected_names[i] for i in np.argsort(out_bcd_fwd)[::-1][:5]]
    top5_bcd_rev = [selected_names[i] for i in np.argsort(out_bcd_rev)[::-1][:5]]
    top5_pe_fwd = [selected_names[i] for i in np.argsort(out_pe_fwd)[::-1][:5]]
    top5_pe_rev = [selected_names[i] for i in np.argsort(out_pe_rev)[::-1][:5]]

    s1, s2 = set(top5_bcd_fwd), set(top5_bcd_rev)
    jac5_bcd = len(s1 & s2) / len(s1 | s2)
    p1, p2 = set(top5_pe_fwd), set(top5_pe_rev)
    jac5_pe = len(p1 & p2) / len(p1 | p2)

    avg_deg_bcd = float(np.mean(np.sum(W_bcd_fwd > 1e-4, axis=1)))
    avg_deg_pe = float(np.mean(np.sum(W_pe_fwd > 1e-4, axis=1)))

    print(f"=== NHANES Real Oral Microbiome (N={X_raw.shape[0]}, p=20, L=2, lam1={lam1}) ===")
    print(f"  Avg in-degree: BCD={avg_deg_bcd:.2f}, PE-Lap={avg_deg_pe:.2f}")
    print(f"  [BCD]    Fwd vs Rev: tau={tau_bcd:.4f}, Top-5 Jaccard={jac5_bcd:.4f}, max_diff={np.max(np.abs(W_bcd_fwd - W_bcd_rev)):.4f}")
    print(f"    Top-5 Fwd: {top5_bcd_fwd}")
    print(f"    Top-5 Rev: {top5_bcd_rev}")
    print(f"  [PE-Lap] Fwd vs Rev: tau={tau_pe:.4f}, Top-5 Jaccard={jac5_pe:.4f}, max_diff={np.max(np.abs(W_pe_fwd - W_pe_rev)):.2e}")
    print(f"    Top-5 Fwd: {top5_pe_fwd}")
    print(f"    Top-5 Rev: {top5_pe_rev}")

    stats = {
        "n_samples": int(X_raw.shape[0]),
        "bcd_tau": float(tau_bcd),
        "bcd_jac5": float(jac5_bcd),
        "bcd_maxdiff": float(np.max(np.abs(W_bcd_fwd - W_bcd_rev))),
        "pe_tau": float(tau_pe),
        "pe_jac5": float(jac5_pe),
        "pe_maxdiff": float(np.max(np.abs(W_pe_fwd - W_pe_rev))),
        "top5_bcd_fwd": top5_bcd_fwd,
        "top5_bcd_rev": top5_bcd_rev,
        "top5_pe_fwd": top5_pe_fwd,
        "top5_pe_rev": top5_pe_rev,
    }
    return stats, out_bcd_fwd, out_bcd_rev, out_pe_fwd, out_pe_rev, selected_names


def make_clean_figure(thm3_res, lam2, stats, out_bcd_fwd, out_bcd_rev, out_pe_fwd, out_pe_rev, names):
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=300)
    plt.subplots_adjust(wspace=0.33, left=0.06, right=0.98, top=0.85, bottom=0.17)

    # Panel A: Exact Theorem 3 Slope-1 Log-Log Verification
    ax = axes[0]
    x_gap = np.array([r["op_gap"] for r in thm3_res])
    y_bound = np.array([r["thm3_bound"] for r in thm3_res])
    y_pe = np.array([r["pe_norm_diff"] for r in thm3_res])
    y_lap = np.array([r["lap_norm_diff"] for r in thm3_res])
    y_bcd = np.array([r["bcd_norm_diff"] for r in thm3_res])

    ax.loglog(x_gap, y_bound, 'k--', linewidth=1.7, label='Thm. 3 Bound ($\\lambda_2^{-1}\\Delta_\\Psi$, slope 1)')
    ax.loglog(x_gap, y_pe, 'o-', color='#3D85C6', linewidth=1.6, markersize=4.8, label='PE-qdODE ($\\gamma=0$)')
    ax.loglog(x_gap, y_lap, '^-', color='#2CA02C', linewidth=1.5, markersize=4.8, label='PE-qdODE-Lap ($\\gamma=0.5$)')
    ax.loglog(x_gap, np.maximum(y_bcd, 1e-5), 's-', color='#E07A5F', linewidth=1.5, markersize=4.5, label='Standard LASSO (BCD)')
    ax.set_xlabel('Operator Gap $\\Delta_\\Psi = \\|\\Psi_u - \\Psi_v\\|_2 / \\sqrt{n}$', fontsize=9.2)
    ax.set_ylabel('Normalized Discrepancy $\\|\\hat{c}_u - \\hat{c}_v\\|_2 / (\\|\\Delta y\\|_2/\\sqrt{n})$', fontsize=8.8)
    ax.set_title('A. Exact Theorem 3 Bound (Slope-1 Law)', fontsize=10, fontweight='bold', pad=8)
    ax.legend(frameon=False, fontsize=7.5, loc='lower right')
    ax.grid(True, which='major', linestyle=':', alpha=0.45)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Panel B: NHANES Oral Microbiome Forward vs Reversed Out-Degree Scatter
    ax = axes[1]
    max_val = max(out_bcd_fwd.max(), out_bcd_rev.max(), out_pe_fwd.max(), out_pe_rev.max()) * 1.15
    ax.plot([0, max_val], [0, max_val], 'k--', linewidth=1.1, alpha=0.65, label='Exact Invariance ($y=x$)')
    ax.scatter(out_bcd_fwd, out_bcd_rev, s=48, color='#E07A5F', alpha=0.88, edgecolor='#333333', linewidth=0.6,
               label=f'LASSO-BCD ($\\tau={stats["bcd_tau"]:.2f}$, Jac={stats["bcd_jac5"]:.2f})')
    ax.scatter(out_pe_fwd, out_pe_rev, s=42, marker='^', color='#3D85C6', alpha=0.92, edgecolor='#1F4E79', linewidth=0.6,
               label=f'PE-qdODE-Lap ($\\tau={stats["pe_tau"]:.2f}$, Jac={stats["pe_jac5"]:.2f})')

    bcd_shift = np.abs(out_bcd_fwd - out_bcd_rev)
    for idx in np.argsort(bcd_shift)[::-1][:4]:
        if bcd_shift[idx] > 0.15:
            ax.annotate(names[idx].replace('_', ' '), (out_bcd_fwd[idx], out_bcd_rev[idx]),
                        xytext=(5, 4), textcoords='offset points', fontsize=7.3, color='#A8381B', style='italic')

    ax.set_xlim(-0.2, max_val)
    ax.set_ylim(-0.2, max_val)
    ax.set_xlabel('Out-Degree (Forward Column Order)', fontsize=9.2)
    ax.set_ylabel('Out-Degree (Reversed Column Order)', fontsize=9.2)
    ax.set_title(f'B. NHANES Oral Microbiome ($N={stats["n_samples"]}$)', fontsize=10, fontweight='bold', pad=8)
    ax.legend(frameon=False, fontsize=7.5, loc='upper left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Panel C: Top-8 Genera Out-Degree Flip Comparison
    ax = axes[2]
    rank_idx = np.argsort(np.maximum(out_bcd_fwd, out_bcd_rev))[::-1][:8]
    y_pos = np.arange(len(rank_idx))[::-1]
    h = 0.25

    ax.barh(y_pos + h, out_bcd_fwd[rank_idx], height=h, color='#E07A5F', alpha=0.90, edgecolor='#444', lw=0.5, label='BCD (Forward)')
    ax.barh(y_pos, out_bcd_rev[rank_idx], height=h, color='#F2CC8F', alpha=0.95, edgecolor='#444', lw=0.5, label='BCD (Reversed)')
    ax.barh(y_pos - h, out_pe_fwd[rank_idx], height=h, color='#3D85C6', alpha=0.90, edgecolor='#1F4E79', lw=0.5, label='PE-qdODE-Lap (Both)')

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"$\\it{{{names[i].replace('_', ' ')}}}$" for i in rank_idx], fontsize=8.0)
    ax.set_xlabel('Reconstructed Out-Degree Strength', fontsize=9.2)
    ax.set_title('C. Hub Collapse on Column Flip (NHANES)', fontsize=10, fontweight='bold', pad=8)
    ax.legend(frameon=False, fontsize=7.4, loc='lower right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig_path = os.path.join(OUT_DIR, "pe_qdode_aml_nhanes_final.png")
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"Saved final figure to {fig_path}")


if __name__ == "__main__":
    thm3_res, lam2 = run_theorem3_clean()
    stats, b_fwd, b_rev, p_fwd, p_rev, gnames = run_nhanes_sparse_check()
    make_clean_figure(thm3_res, lam2, stats, b_fwd, b_rev, p_fwd, p_rev, gnames)
    with open(os.path.join(OUT_DIR, "pe_qdode_aml_final_summary.json"), "w") as f:
        json.dump({"theorem3_clean": thm3_res, "nhanes_sparse": stats}, f, indent=2)
