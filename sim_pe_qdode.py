import os
import json
import numpy as np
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

OUT_DIR = "/working_dir/c_5ce4fcde7ba92066/artifacts/file_generation/ttl=63d/output"
os.makedirs(OUT_DIR, exist_ok=True)


def legendre_basis(x, L=3):
    x_min, x_max = np.min(x), np.max(x)
    if x_max - x_min < 1e-12:
        u = np.zeros_like(x)
    else:
        u = 2.0 * (x - x_min) / (x_max - x_min) - 1.0
    cols = []
    if L >= 1:
        cols.append(u)
    if L >= 2:
        cols.append(0.5 * (3.0 * u**2 - 1.0))
    if L >= 3:
        cols.append(0.5 * (5.0 * u**3 - 3.0 * u))
    if L >= 4:
        cols.append(0.125 * (35.0 * u**4 - 30.0 * u**2 + 3.0))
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


def solve_group_lasso_bcd(blocks, y, lam1, max_iter=400, tol=1e-7):
    """Fast sequential Block Coordinate Descent (BCD) for Group-LASSO (lam2=0)."""
    n = len(y)
    m = len(blocks)
    L = blocks[0].shape[1]
    C = np.zeros((m, L))
    # Precompute small LxL Gram matrices G_k = B_k^T B_k / n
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


def compute_block_similarity(blocks, tau=0.85):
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


def solve_pe_qdode_fista(blocks, y, lam1, lam2, gamma=0.0, W=None, max_iter=1500, tol=1e-9):
    """Permutation-Equivariant Integral qdODE (PE-qdODE) via FISTA."""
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


def generate_collinear_qdode_data(seed=42, n=80, p=18, L=3, rho_target=0.995, noise_sd=0.08):
    rng = np.random.default_rng(seed)
    E = np.linspace(1.0, 10.0, n)
    Y = np.zeros((n, p))

    cluster_betas = [0.65, 1.35, 2.05]
    sigma_pert = np.sqrt(max(1e-10, (1.0 - rho_target**2) / (rho_target**2)))

    for c_idx, beta in enumerate(cluster_betas):
        base = (E / 5.0) ** beta
        base = (base - base.mean()) / base.std()
        for j in range(4):
            node = c_idx * 4 + j
            pert = rng.normal(0, 1, size=n)
            pert = np.convolve(pert, np.ones(3)/3.0, mode='same')
            pert = (pert - pert.mean()) / pert.std()
            Y[:, node] = base + sigma_pert * pert

    extra_funcs = [
        np.log(E),
        np.sin(0.6 * E),
        np.cos(0.5 * E),
        1.0 / (1.0 + np.exp(-(E - 5.5))),
        np.sqrt(E) * np.sin(0.35 * E),
        np.exp(-0.25 * E),
    ]
    for idx in range(p - 12):
        fn = extra_funcs[idx % len(extra_funcs)]
        Y[:, 12 + idx] = (fn - fn.mean()) / fn.std() + 0.1 * rng.normal(0, 1, size=n)

    blocks = build_integral_blocks(E, Y, L=L)

    A_true = np.zeros((p, p))
    C_true = np.zeros((p, p, L))
    true_hubs = [3, 7, 11]

    for target in range(p):
        cand_hubs = [h for h in true_hubs if h != target]
        chosen_hubs = rng.choice(cand_hubs, size=2, replace=False)
        for h in chosen_hubs:
            A_true[target, h] = 1.0
            C_true[target, h, :] = rng.uniform(0.6, 1.1, size=L) * rng.choice([-1, 1], size=L)
        other_pool = [k for k in range(12, p) if k != target]
        if other_pool:
            k_other = rng.choice(other_pool)
            A_true[target, k_other] = 1.0
            C_true[target, k_other, :] = rng.uniform(0.3, 0.5, size=L) * rng.choice([-1, 1], size=L)

    Delta_Y = np.zeros((n, p))
    for target in range(p):
        signal = np.zeros(n)
        for k in range(p):
            if A_true[target, k] > 0:
                signal += blocks[k] @ C_true[target, k, :]
        signal_std = np.std(signal) + 1e-12
        Delta_Y[:, target] = signal + noise_sd * signal_std * rng.normal(0, 1, size=n)

    return E, Y, blocks, Delta_Y, A_true, C_true


def reconstruct_network(blocks, Delta_Y, method="bcd", lam1=0.15, lam2=0.12, gamma=0.0):
    p = len(blocks)
    W_net = np.zeros((p, p))
    for target in range(p):
        idx_others = [k for k in range(p) if k != target]
        sub_blocks = [blocks[k] for k in idx_others]
        y = Delta_Y[:, target]
        if method == "bcd":
            C = solve_group_lasso_bcd(sub_blocks, y, lam1=lam1)
        elif method == "pe":
            C = solve_pe_qdode_fista(sub_blocks, y, lam1=lam1, lam2=lam2, gamma=0.0)
        elif method == "pe_lap":
            W_sim = compute_block_similarity(sub_blocks, tau=0.85)
            C = solve_pe_qdode_fista(sub_blocks, y, lam1=lam1, lam2=lam2, gamma=gamma, W=W_sim)
        else:
            raise ValueError(method)
        norms = np.linalg.norm(C, axis=1)
        for pos, k in enumerate(idx_others):
            W_net[target, k] = norms[pos]
    return W_net


def run_experiments():
    print("=== Experiment 1: Column-Permutation Attack (25 Random Permutations) ===")
    E, Y, blocks, Delta_Y, A_true, C_true = generate_collinear_qdode_data(
        seed=2026, n=80, p=18, L=3, rho_target=0.998, noise_sd=0.05
    )
    p = Y.shape[1]
    n_perms = 25
    rng = np.random.default_rng(123)
    perms = [np.arange(p)] + [rng.permutation(p) for _ in range(n_perms - 1)]

    methods = [
        ("Standard LASSO-qdODE (BCD)", "bcd", 0.15, 0.0, 0.0),
        ("PE-qdODE (FISTA, $\\gamma=0$)", "pe", 0.15, 0.12, 0.0),
        ("PE-qdODE-Lap (FISTA, $\\gamma=0.25$)", "pe_lap", 0.15, 0.12, 0.25),
    ]

    summary = {}
    outdeg_records = {}
    first_vs_last = {}

    for label, mkey, l1, l2, gam in methods:
        W_canon_list = []
        out_degs = []
        first_deg_cluster = []
        last_deg_cluster = []
        aurocs = []

        for pi in perms:
            inv_pi = np.argsort(pi)
            blocks_p = [blocks[i] for i in pi]
            DY_p = Delta_Y[:, pi]
            W_p = reconstruct_network(blocks_p, DY_p, method=mkey, lam1=l1, lam2=l2, gamma=gam)
            W_canon = W_p[np.ix_(inv_pi, inv_pi)]
            W_canon_list.append(W_canon)

            out_str = W_canon.sum(axis=0)
            out_degs.append(out_str)

            out_str_p = W_p.sum(axis=0)
            for c_idx in range(3):
                members = [c_idx * 4 + j for j in range(4)]
                pos_in_perm = [int(inv_pi[m_node]) for m_node in members]
                first_pos = min(pos_in_perm)
                last_pos = max(pos_in_perm)
                first_deg_cluster.append(out_str_p[first_pos])
                last_deg_cluster.append(out_str_p[last_pos])

            mask = ~np.eye(p, dtype=bool)
            aurocs.append(roc_auc_score(A_true[mask], W_canon[mask]))

        taus = []
        jaccards = []
        max_diffs = []
        for i in range(n_perms):
            for j in range(i + 1, n_perms):
                tau_val, _ = kendalltau(out_degs[i], out_degs[j])
                taus.append(tau_val)
                top_i = set(np.argsort(out_degs[i])[-3:])
                top_j = set(np.argsort(out_degs[j])[-3:])
                jaccards.append(len(top_i & top_j) / len(top_i | top_j))
                max_diffs.append(np.max(np.abs(W_canon_list[i] - W_canon_list[j])))

        summary[label] = {
            "kendall_tau_mean": float(np.mean(taus)),
            "kendall_tau_min": float(np.min(taus)),
            "top3_jaccard_mean": float(np.mean(jaccards)),
            "max_perm_diff": float(np.max(max_diffs)),
            "first_in_cluster_outdeg": float(np.mean(first_deg_cluster)),
            "last_in_cluster_outdeg": float(np.mean(last_deg_cluster)),
            "auroc_mean": float(np.mean(aurocs)),
            "auroc_std": float(np.std(aurocs)),
        }
        outdeg_records[label] = np.array(out_degs)
        first_vs_last[label] = (np.mean(first_deg_cluster), np.mean(last_deg_cluster))
        print(f"\n[{label}]")
        for k, v in summary[label].items():
            print(f"  {k}: {v:.6f}")

    # === Experiment 2: Verification of Theorem 3 Grouping Bound ===
    print("\n=== Experiment 2: Theorem 3 Grouping Bound Scaling vs sqrt(1 - rho) ===")
    rhos = [0.80, 0.90, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9998]
    lam1_t3, lam2_t3 = 0.12, 0.20
    emp_diffs_pe = []
    emp_diffs_bcd = []
    theo_bounds = []
    psi_diffs = []
    thm3_rows = []

    for rho in rhos:
        E2, Y2, blocks2, DY2, _, _ = generate_collinear_qdode_data(
            seed=99, n=80, p=18, L=3, rho_target=rho, noise_sd=0.05
        )
        target = 15
        idx_others = [k for k in range(18) if k != target]
        sub_b = [blocks2[k] for k in idx_others]
        y_vec = DY2[:, target]

        C_pe = solve_pe_qdode_fista(sub_b, y_vec, lam1=lam1_t3, lam2=lam2_t3, gamma=0.0)
        C_bcd = solve_group_lasso_bcd(sub_b, y_vec, lam1=lam1_t3)

        u, v = 0, 1
        d_pe = float(np.linalg.norm(C_pe[u] - C_pe[v]))
        d_bcd = float(np.linalg.norm(C_bcd[u] - C_bcd[v]))
        psi_norm = float(np.linalg.norm(sub_b[u] - sub_b[v], ord=2))
        bound = float((np.linalg.norm(y_vec) / (len(y_vec) * lam2_t3)) * psi_norm)

        emp_diffs_pe.append(d_pe)
        emp_diffs_bcd.append(d_bcd)
        theo_bounds.append(bound)
        psi_diffs.append(float(np.sqrt(1.0 - rho)))
        thm3_rows.append({
            "rho": rho,
            "sqrt_1_minus_rho": float(np.sqrt(1.0 - rho)),
            "bcd_diff": d_bcd,
            "pe_diff": d_pe,
            "thm3_bound": bound,
            "bound_holds": bool(d_pe <= bound + 1e-12),
        })
        print(f"  rho={rho:.4f} | sqrt(1-rho)={np.sqrt(1-rho):.4f} | BCD diff={d_bcd:.4f} | PE diff={d_pe:.4f} | Thm3 Bound={bound:.4f} | Holds={d_pe <= bound + 1e-12}")

    # === Plot Publication-Grade 3-Panel Figure ===
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.2), dpi=300)
    plt.subplots_adjust(wspace=0.30, left=0.06, right=0.98, top=0.86, bottom=0.17)

    # Panel A: Out-degree variance across 25 column permutations for Cluster-1 members
    ax = axes[0]
    bcd_mat = outdeg_records["Standard LASSO-qdODE (BCD)"][:, :4]
    pe_mat = outdeg_records["PE-qdODE-Lap (FISTA, $\\gamma=0.25$)"][:, :4]
    x_pos = np.arange(4)
    width = 0.34
    bcd_means, bcd_stds = bcd_mat.mean(axis=0), bcd_mat.std(axis=0)
    pe_means, pe_stds = pe_mat.mean(axis=0), pe_mat.std(axis=0)

    ax.bar(x_pos - width/2, bcd_means, width, yerr=bcd_stds, capsize=3,
           color='#E07A5F', alpha=0.88, edgecolor='#444444', linewidth=0.7, label='Standard LASSO (BCD)')
    ax.bar(x_pos + width/2, pe_means, width, yerr=pe_stds, capsize=3,
           color='#3D85C6', alpha=0.88, edgecolor='#444444', linewidth=0.7, label='PE-qdODE-Lap (FISTA)')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(['Node 1\n(Twin)', 'Node 2\n(Twin)', 'Node 3\n(Twin)', 'Node 4\n(True Hub)'], fontsize=8.5)
    ax.set_ylabel('Reconstructed Out-Degree Strength', fontsize=9.5)
    ax.set_title('A. Permutation Variance in Collinear Cluster', fontsize=10, fontweight='bold', pad=8)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Panel B: First-indexed vs Last-indexed variable in collinear cluster
    ax = axes[1]
    m_labels = ['Standard\nLASSO (BCD)', 'PE-qdODE\n($\\gamma=0$)', 'PE-qdODE-Lap\n($\\gamma=0.25$)']
    first_vals = [first_vs_last[m[0]][0] for m in methods]
    last_vals = [first_vs_last[m[0]][1] for m in methods]
    x_m = np.arange(len(m_labels))
    w2 = 0.34
    b1 = ax.bar(x_m - w2/2, first_vals, w2, color='#D95F02', alpha=0.85, edgecolor='#444444', linewidth=0.7, label='First-indexed in cluster')
    b2 = ax.bar(x_m + w2/2, last_vals, w2, color='#7570B3', alpha=0.85, edgecolor='#444444', linewidth=0.7, label='Last-indexed in cluster')
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2, h + 0.03, f'{h:.2f}', ha='center', va='bottom', fontsize=7.5)
    ax.set_ylim(0, max(first_vals + last_vals) * 1.24)
    ax.set_xticks(x_m)
    ax.set_xticklabels(m_labels, fontsize=8.5)
    ax.set_ylabel('Mean Out-Degree Across 25 Permutations', fontsize=9.5)
    ax.set_title('B. Index-Order Spurious Hub Bias', fontsize=10, fontweight='bold', pad=8)
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Panel C: Theorem 3 Log-Log Verification
    ax = axes[2]
    x_sq = np.array(psi_diffs)
    ax.loglog(x_sq, theo_bounds, 'k--', linewidth=1.6, label='Theorem 3 Upper Bound')
    ax.loglog(x_sq, emp_diffs_pe, 'o-', color='#3D85C6', linewidth=1.6, markersize=5, label='PE-qdODE $\\|\\hat{c}_u - \\hat{c}_v\\|_2$')
    ax.loglog(x_sq, np.maximum(emp_diffs_bcd, 1e-6), 's-', color='#E07A5F', linewidth=1.5, markersize=5, label='LASSO-BCD $\\|\\hat{c}_u - \\hat{c}_v\\|_2$')
    ax.set_xlabel('$\\sqrt{1 - \\rho}$ (Collinearity Gap)', fontsize=9.5)
    ax.set_ylabel('Block Discrepancy $\\|\\hat{c}_u - \\hat{c}_v\\|_2$', fontsize=9.5)
    ax.set_title('C. Theorem 3 Grouping Bound Verification', fontsize=10, fontweight='bold', pad=8)
    ax.legend(frameon=False, fontsize=7.8, loc='lower right')
    ax.grid(True, which='major', linestyle=':', alpha=0.45)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig_path = os.path.join(OUT_DIR, "pe_qdode_aml_verification.png")
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)

    with open(os.path.join(OUT_DIR, "pe_qdode_summary.json"), "w") as f:
        json.dump({"exp1_permutation": summary, "exp2_theorem3": thm3_rows}, f, indent=2)
    print(f"\nSaved figure to {fig_path}")


if __name__ == "__main__":
    run_experiments()
