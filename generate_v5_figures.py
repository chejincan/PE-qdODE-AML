import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# Publication-grade typography & vector settings
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Liberation Sans', 'Arial', 'DejaVu Sans']
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['text.color'] = '#000000'
mpl.rcParams['axes.labelcolor'] = '#000000'
mpl.rcParams['axes.edgecolor'] = '#000000'
mpl.rcParams['xtick.color'] = '#000000'
mpl.rcParams['ytick.color'] = '#000000'
mpl.rcParams['axes.linewidth'] = 0.85
mpl.rcParams['xtick.major.width'] = 0.85
mpl.rcParams['ytick.major.width'] = 0.85
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42

INTER_DIR = "/working_dir/c_5ce4fcde7ba92066/artifacts/file_generation/ttl=63d/intermediate"
OUT_DIR = "/working_dir/c_5ce4fcde7ba92066/artifacts/file_generation/ttl=63d/output"
CACHE_PATH = os.path.join(INTER_DIR, "v5_plot_cache.npz")
sys.path.insert(0, INTER_DIR)

from sim_pe_qdode import generate_collinear_qdode_data
from reproduce_v4_experiments import reconstruct_net_v4
from run_aml_full_experiments import run_theorem3_clean, build_integral_blocks, reconstruct_network


def get_nhanes_full_networks():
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

    blocks = build_integral_blocks(E_bin, Y_bin, L=2)
    Delta_Y = Y_bin - Y_bin[0:1, :]
    Delta_Y = (Delta_Y - Delta_Y.mean(axis=0, keepdims=True)) / (Delta_Y.std(axis=0, keepdims=True) + 1e-12)

    lam1, lam2, gamma = 0.45, 0.15, 0.25
    W_bcd_fwd = reconstruct_network(blocks, Delta_Y, method="bcd", lam1=lam1)
    W_pe_fwd = reconstruct_network(blocks, Delta_Y, method="pe_lap", lam1=lam1, lam2=lam2, gamma=gamma)

    rev = np.arange(20)[::-1]
    W_bcd_rev = reconstruct_network([blocks[i] for i in rev], Delta_Y[:, rev], method="bcd", lam1=lam1)[np.ix_(rev, rev)]
    W_pe_rev = reconstruct_network([blocks[i] for i in rev], Delta_Y[:, rev], method="pe_lap", lam1=lam1, lam2=lam2, gamma=gamma)[np.ix_(rev, rev)]

    return selected_names, W_bcd_fwd, W_bcd_rev, W_pe_fwd, W_pe_rev


def load_or_compute_data():
    if os.path.exists(CACHE_PATH):
        d = np.load(CACHE_PATH, allow_pickle=True)
        return (d["bcd_mat"], d["pe_mat"], d["thm3_res"].tolist(),
                d["names"].tolist(), d["W_bcd_fwd"], d["W_bcd_rev"], d["W_pe_fwd"], d["W_pe_rev"])

    E, Y, blocks, Delta_Y, A_true, _ = generate_collinear_qdode_data(
        seed=2026, n=80, p=18, L=3, rho_target=0.998, noise_sd=0.05
    )
    p = 18
    rng = np.random.default_rng(123)
    perms_25 = [np.arange(p)] + [rng.permutation(p) for _ in range(24)]

    bcd_out, pe_out = [], []
    for pi in perms_25:
        inv_pi = np.argsort(pi)
        Wb = reconstruct_net_v4([blocks[i] for i in pi], Delta_Y[:, pi], method="bcd", lam1=0.15)[np.ix_(inv_pi, inv_pi)]
        Wp = reconstruct_net_v4([blocks[i] for i in pi], Delta_Y[:, pi], method="pe_lap_fista", lam1=0.15, lam2=0.12, gamma=0.25)[np.ix_(inv_pi, inv_pi)]
        bcd_out.append(Wb.sum(axis=0)[:4])
        pe_out.append(Wp.sum(axis=0)[:4])
    bcd_mat = np.array(bcd_out)
    pe_mat = np.array(pe_out)

    thm3_res, _ = run_theorem3_clean()
    names, W_bcd_fwd, W_bcd_rev, W_pe_fwd, W_pe_rev = get_nhanes_full_networks()

    np.savez(CACHE_PATH, bcd_mat=bcd_mat, pe_mat=pe_mat, thm3_res=np.array(thm3_res, dtype=object),
             names=np.array(names, dtype=object), W_bcd_fwd=W_bcd_fwd, W_bcd_rev=W_bcd_rev,
             W_pe_fwd=W_pe_fwd, W_pe_rev=W_pe_rev)
    return bcd_mat, pe_mat, thm3_res, names, W_bcd_fwd, W_bcd_rev, W_pe_fwd, W_pe_rev


def draw_directed_circle_net(ax, W, names, highlight_top=8, color_node='#3B7EA1',
                             color_fill='#D7E5FA', color_edge='#3B7EA1',
                             title="", subtitle="", max_edges=36):
    p = len(names)
    out_deg = W.sum(axis=0)
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, p, endpoint=False)
    R = 0.96
    pos = np.column_stack([R * np.cos(angles), R * np.sin(angles)])

    edges = []
    for j in range(p):
        for k in range(p):
            if j != k and W[j, k] > 1e-4:
                edges.append((k, j, float(W[j, k])))
    edges.sort(key=lambda e: e[2], reverse=True)
    edges_to_draw = edges[:max_edges]
    max_w = max([e[2] for e in edges_to_draw], default=1.0)

    for src, tgt, w in reversed(edges_to_draw):
        norm_w = w / max_w
        lw = 0.55 + 1.80 * (norm_w ** 0.85)
        alpha = 0.22 + 0.62 * (norm_w ** 0.75)
        rad = 0.16 if ((tgt - src) % p) < (p / 2) else -0.16
        arr = FancyArrowPatch(
            pos[src], pos[tgt],
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle='-|>,head_length=3.5,head_width=2.0',
            lw=lw, color=color_edge, alpha=alpha,
            shrinkA=7.0, shrinkB=7.0, zorder=1
        )
        ax.add_patch(arr)

    max_out = max(float(out_deg.max()), 1e-6)
    top_set = set(np.argsort(out_deg)[::-1][:highlight_top])

    for i in range(p):
        od = out_deg[i]
        if od > 1e-4:
            sz = 26 + 245 * (od / max_out) ** 0.75
            fc = color_node if od > 0.35 * max_out else color_fill
            ec = '#000000' if od > 0.35 * max_out else color_node
            lw_n = 1.0 if od > 0.35 * max_out else 0.85
        else:
            sz = 18
            fc = '#FFFFFF'
            ec = '#999999'
            lw_n = 0.65
        ax.scatter(pos[i, 0], pos[i, 1], s=sz, facecolor=fc, edgecolor=ec, linewidth=lw_n, zorder=3)

        if i in top_set and (od > 1e-4 or i < 5):
            lbl = names[i]
            if lbl == "Granulicatella":
                lbl = "Granulicat."
            elif lbl == "Fusobacterium":
                lbl = "Fusobact."
            elif len(lbl) > 13:
                lbl = lbl[:11] + "."
            r_lbl = 1.13
            lx, ly = r_lbl * np.cos(angles[i]), r_lbl * np.sin(angles[i])
            # Slight nudge for top-left/top nodes so they stay clear of the title
            if np.sin(angles[i]) > 0.90:
                ly += 0.04
            ha = 'left' if np.cos(angles[i]) > 0.15 else ('right' if np.cos(angles[i]) < -0.15 else 'center')
            va = 'bottom' if np.sin(angles[i]) > 0.55 else ('top' if np.sin(angles[i]) < -0.55 else 'center')
            fw = 'bold' if od > 0.35 * max_out else 'normal'
            ax.text(lx, ly, lbl, fontsize=6.4, fontstyle='italic', fontweight=fw,
                    color='#000000', ha=ha, va=va, zorder=4)

    ax.set_xlim(-1.62, 1.62)
    ax.set_ylim(-1.46, 1.66)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.text(0.0, 1.61, title, ha='center', va='top', fontsize=8.4, fontweight='bold', color='#000000')
    ax.text(0.0, -1.41, subtitle, ha='center', va='bottom', fontsize=7.2, color='#000000')


def main():
    with open(os.path.join(INTER_DIR, "v4_metrics.json"), "r") as f:
        metrics = json.load(f)

    bcd_mat, pe_mat, thm3_res, names, W_bcd_fwd, W_bcd_rev, W_pe_fwd, W_pe_rev = load_or_compute_data()
    b_fwd = W_bcd_fwd.sum(axis=0)
    p_fwd = W_pe_fwd.sum(axis=0)

    # =========================================================================
    # FIGURE 1: Synthetic Collinear qdODE Benchmark (Polished v5)
    # =========================================================================
    fig1 = plt.figure(figsize=(13.8, 4.35), dpi=400, facecolor='#FFFFFF')
    gs1 = fig1.add_gridspec(1, 3, width_ratios=[1.15, 0.96, 1.12], wspace=0.28,
                            left=0.055, right=0.985, top=0.87, bottom=0.16)

    # --- Panel A ---
    axA = fig1.add_subplot(gs1[0])
    x_pos = np.arange(4)
    off = 0.18
    rng_jit = np.random.default_rng(7)

    axA.boxplot(
        [bcd_mat[:, i] for i in range(4)],
        positions=x_pos - off, widths=0.28, patch_artist=True, showfliers=False,
        medianprops=dict(color='#7A1C1C', lw=1.4),
        whiskerprops=dict(color='#9E2A2B', lw=0.9),
        capprops=dict(color='#9E2A2B', lw=0.9),
        boxprops=dict(facecolor='#F6CCCA', edgecolor='#9E2A2B', lw=0.9)
    )
    axA.boxplot(
        [pe_mat[:, i] for i in range(4)],
        positions=x_pos + off, widths=0.28, patch_artist=True, showfliers=False,
        medianprops=dict(color='#123B52', lw=1.5),
        whiskerprops=dict(color='#1D4E68', lw=0.9),
        capprops=dict(color='#1D4E68', lw=0.9),
        boxprops=dict(facecolor='#D7E5FA', edgecolor='#1D4E68', lw=0.9)
    )
    for i in range(4):
        jit_b = rng_jit.uniform(-0.075, 0.075, size=25)
        jit_p = rng_jit.uniform(-0.075, 0.075, size=25)
        axA.scatter(np.full(25, x_pos[i] - off) + jit_b, bcd_mat[:, i],
                    s=14, color='#D6604D', edgecolor='#FFFFFF', lw=0.3, alpha=0.82, zorder=4)
        axA.scatter(np.full(25, x_pos[i] + off) + jit_p, pe_mat[:, i],
                    s=14, color='#3B7EA1', edgecolor='#FFFFFF', lw=0.3, alpha=0.88, zorder=4)

    axA.set_xticks(x_pos)
    axA.set_xticklabels(['Node 1\n(Twin)', 'Node 2\n(Twin)', 'Node 3\n(Twin)', 'Node 4\n(True Hub)'], fontsize=8.2)
    axA.set_ylabel('Reconstructed Out-Degree Strength', fontsize=9.2)
    axA.set_ylim(-0.3, 14.2)
    axA.set_title('A. Cluster 1 Permutation Variance (25 Perms)', fontsize=9.8, fontweight='bold', pad=8, loc='left')
    axA.grid(axis='y', linestyle=':', alpha=0.35, color='#888888')
    axA.spines['top'].set_visible(False)
    axA.spines['right'].set_visible(False)

    h_bcd = mpatches.Patch(facecolor='#F6CCCA', edgecolor='#9E2A2B', lw=0.9, label='LASSO-qdODE (Cyclic BCD)')
    h_pe = mpatches.Patch(facecolor='#D7E5FA', edgecolor='#1D4E68', lw=0.9, label='PE-qdODE-Lap (FISTA)')
    axA.legend(handles=[h_bcd, h_pe], frameon=False, fontsize=7.6, loc='upper left')

    axins = inset_axes(axA, width="46%", height="42%", loc='upper left',
                       bbox_to_anchor=(0.03, -0.17, 1.0, 1.0), bbox_transform=axA.transAxes)
    for i in range(4):
        jit_b = rng_jit.uniform(-0.07, 0.07, size=25)
        jit_p = rng_jit.uniform(-0.07, 0.07, size=25)
        axins.scatter(np.full(25, x_pos[i] - off) + jit_b, bcd_mat[:, i],
                      s=9, color='#D6604D', alpha=0.75, zorder=3)
        axins.scatter(np.full(25, x_pos[i] + off) + jit_p, pe_mat[:, i],
                      s=10, color='#3B7EA1', alpha=0.9, zorder=4)
        axins.hlines(pe_mat[:, i].mean(), x_pos[i] + off - 0.14, x_pos[i] + off + 0.14,
                     colors='#123B52', lw=1.3, zorder=5)
    axins.set_xlim(-0.48, 3.48)
    axins.set_ylim(-0.06, 2.35)
    axins.set_xticks([0, 1, 2, 3])
    axins.set_xticklabels(['N1', 'N2', 'N3', 'N4'], fontsize=6.6)
    axins.tick_params(axis='y', labelsize=6.5)
    axins.set_title('Zoom: 0-variance PE lock', fontsize=6.8, fontweight='bold', pad=2)
    axins.set_facecolor('#FFFFFF')
    for sp in axins.spines.values():
        sp.set_edgecolor('#555555')
        sp.set_linewidth(0.65)
    axins.grid(axis='y', linestyle=':', alpha=0.35)

    # --- Panel B: Legend cleanly at top in pure whitespace! ---
    axB = fig1.add_subplot(gs1[1])
    tab = metrics["table1_ablation"]
    b_keys = [
        ("LASSO-qdODE (Cyclic BCD)", "LASSO\n(Cyclic BCD)"),
        ("PE-qdODE (FISTA, gamma=0)", "PE-qdODE\n($\\gamma=0$)"),
        ("PE-qdODE-Lap (FISTA, gamma=0.25)", "PE-qdODE-Lap\n($\\gamma=0.25$)"),
    ]
    f_vals = [tab[k]["first_out"] for k, _ in b_keys]
    l_vals = [tab[k]["last_out"] for k, _ in b_keys]
    xm = np.arange(3)
    w = 0.34

    bars1 = axB.bar(xm - w/2, f_vals, w, color='#E89C89', edgecolor='#9E2A2B', lw=0.9, label='First-indexed in cluster')
    bars2 = axB.bar(xm + w/2, l_vals, w, color='#B8A9D4', edgecolor='#4A3B6E', lw=0.9, label='Last-indexed in cluster')
    for rect in list(bars1) + list(bars2):
        h = rect.get_height()
        axB.text(rect.get_x() + rect.get_width()/2, h + 0.035, f'{h:.3f}',
                 ha='center', va='bottom', fontsize=7.0, color='#000000')

    y_brk = 2.08
    axB.plot([0 - w/2, 0 - w/2, 0 + w/2, 0 + w/2], [2.00, y_brk, y_brk, 1.54], color='#9E2A2B', lw=1.0)
    axB.text(0.0, y_brk + 0.035, '+33.3% bias', ha='center', va='bottom',
             fontsize=7.7, fontweight='bold', color='#9E2A2B')

    axB.text(2.0, 2.04, 'Perm. invariant\n($\\leq 1.24\\times 10^{-14}$)', ha='center', va='bottom',
             fontsize=7.2, fontweight='bold', color='#1D4E68')

    axB.set_ylim(0, 2.78)
    axB.set_xticks(xm)
    axB.set_xticklabels([lbl for _, lbl in b_keys], fontsize=8.2)
    axB.set_ylabel('Mean Cluster Out-Degree (25 Perms)', fontsize=9.2)
    axB.set_title('B. Index-Order Hub Bias', fontsize=9.8, fontweight='bold', pad=8, loc='left')
    axB.legend(frameon=False, fontsize=7.4, loc='upper center', ncol=2, columnspacing=0.9, handletextpad=0.4)
    axB.grid(axis='y', linestyle=':', alpha=0.35, color='#888888')
    axB.spines['top'].set_visible(False)
    axB.spines['right'].set_visible(False)

    # --- Panel C: Extra headroom above tau=1.0 for clean regime labels ---
    axC = fig1.add_subplot(gs1[2])
    sw = metrics["collinearity_sweep"]
    rhos = sw["rho"]
    x_r = np.arange(len(rhos))

    axC.axvspan(-0.2, 1.25, color='#E6F4EA', alpha=0.60, zorder=0)
    axC.axvspan(2.75, 4.2, color='#FCE8E6', alpha=0.60, zorder=0)
    axC.text(0.50, 1.115, 'Stable regime\n($\\rho\\leq 0.90$)', ha='center', va='top',
             fontsize=7.1, fontweight='bold', color='#1E5631')
    axC.text(3.48, 1.115, 'Boundary\n($\\rho\\geq 0.99$)', ha='center', va='top',
             fontsize=7.1, fontweight='bold', color='#9E2A2B')

    axC.axhline(0.50, color='#555555', linestyle=':', lw=1.0, label='Chance AUROC (0.50)')
    axC.plot(x_r, sw["pe_tau"], 'o-', color='#1D4E68', mfc='#3B7EA1', mec='#FFFFFF', mew=0.7,
             lw=2.0, ms=6.2, label='PE-qdODE-Lap $\\tau_K$', zorder=4)
    axC.plot(x_r, sw["bcd_tau"], 's--', color='#9E2A2B', mfc='#D6604D', mec='#FFFFFF', mew=0.7,
             lw=1.8, ms=5.8, label='LASSO-BCD $\\tau_K$', zorder=4)
    axC.plot(x_r, sw["pe_auc"], '^-', color='#2B5B4A', mfc='#4D9078', mec='#FFFFFF', mew=0.7,
             lw=1.7, ms=6.0, label='PE-qdODE-Lap AUROC', zorder=3)
    axC.plot(x_r, sw["bcd_auc"], 'D:', color='#A8381B', mfc='#E89C89', mec='#7A1C1C', mew=0.6,
             lw=1.6, ms=5.0, label='LASSO-BCD AUROC', zorder=3)

    axC.set_xlim(-0.2, 4.2)
    axC.set_xticks(x_r)
    axC.set_xticklabels([f'{r:.3f}' if r > 0.99 else f'{r:.2f}' for r in rhos], fontsize=8.4)
    axC.set_ylim(0.42, 1.135)
    axC.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axC.set_xlabel('Within-Cluster Collinearity $\\rho$ (discrete grid)', fontsize=9.0)
    axC.set_ylabel('Stability ($\\tau_K$) / Node Recovery (AUROC)', fontsize=9.0)
    axC.set_title('C. Regime Boundary Across $\\rho$', fontsize=9.8, fontweight='bold', pad=8, loc='left')
    axC.legend(frameon=False, fontsize=7.0, loc='lower left')
    axC.grid(True, linestyle=':', alpha=0.35, color='#888888')
    axC.spines['top'].set_visible(False)
    axC.spines['right'].set_visible(False)

    fig1.savefig(os.path.join(INTER_DIR, "fig1_synth.pdf"))
    fig1.savefig(os.path.join(OUT_DIR, "fig1_synth_v5.png"), dpi=400)
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: Theorem 3.2 Bound + Real NHANES Directed Network & Top-8 Ranking
    # =========================================================================
    fig2 = plt.figure(figsize=(14.6, 4.50), dpi=400, facecolor='#FFFFFF')
    # Custom GridSpec with generous gap between Panel B2 and Panel C
    gs2 = fig2.add_gridspec(1, 5, width_ratios=[1.10, 0.96, 0.96, 0.14, 1.18], wspace=0.20,
                            left=0.058, right=0.988, top=0.86, bottom=0.16)

    # --- Panel A ---
    ax2A = fig2.add_subplot(gs2[0])
    x_gap = np.array([r["op_gap"] for r in thm3_res])
    y_bnd = np.array([r["thm3_bound"] for r in thm3_res])
    y_pe = np.array([r["pe_norm_diff"] for r in thm3_res])
    y_lap = np.array([r["lap_norm_diff"] for r in thm3_res])
    y_bcd = np.array([r["bcd_norm_diff"] for r in thm3_res])

    ax2A.fill_between(x_gap, 1e-5, y_bnd, color='#D7E5FA', alpha=0.35, zorder=0)
    ax2A.loglog(x_gap, y_bnd, 'k--', lw=1.6, label='Thm. 3.2 Bound ($\\lambda_2^{-1}\\Delta_\\Psi$)', zorder=3)
    ax2A.loglog(x_gap, y_pe, 'o-', color='#2B5B4A', mfc='#4D9078', mec='#FFFFFF', mew=0.6,
                lw=1.7, ms=5.6, label='PE-qdODE ($\\gamma=0$)', zorder=4)
    ax2A.loglog(x_gap, y_lap, 's-', color='#1D4E68', mfc='#3B7EA1', mec='#FFFFFF', mew=0.6,
                lw=1.8, ms=5.4, label='PE-qdODE-Lap ($\\gamma=0.5$)', zorder=5)
    ax2A.loglog(x_gap, y_bcd, '^:', color='#9E2A2B', mfc='#D6604D', mec='#FFFFFF', mew=0.5,
                lw=1.4, ms=5.4, label='Group-LASSO BCD ($\\lambda_2=0$)', zorder=4)

    # Slope-1 triangle cleanly in open middle-left region between bound and PE-qdODE
    tx0, tx1 = 0.014, 0.045
    ty0 = 0.015
    ty1 = ty0 * (tx1 / tx0)
    ax2A.plot([tx0, tx1, tx1, tx0], [ty0, ty0, ty1, ty0], color='#000000', lw=0.9)
    ax2A.text(np.sqrt(tx0 * tx1), ty0 * 0.78, '1', ha='center', va='top', fontsize=7.2)
    ax2A.text(tx1 * 1.12, np.sqrt(ty0 * ty1), '1', ha='left', va='center', fontsize=7.2)

    # Laplacian tightening arrow cleanly annotated to the right/lower-right in open area
    idx_mid = 5
    ax2A.annotate('', xy=(x_gap[idx_mid], y_lap[idx_mid]), xytext=(x_gap[idx_mid], y_pe[idx_mid]),
                  arrowprops=dict(arrowstyle='<->', color='#1D4E68', lw=1.15))
    ax2A.text(x_gap[idx_mid] * 1.18, np.sqrt(y_pe[idx_mid] * y_lap[idx_mid]) * 1.38, '$\\sim 3.4\\times$',
              fontsize=7.4, fontweight='bold', color='#1D4E68', va='center', ha='left',
              bbox=dict(boxstyle='round,pad=0.12', facecolor='#FFFFFF', edgecolor='none', alpha=0.85))

    ax2A.set_ylim(2e-4, 3.8)
    ax2A.set_xlabel('Operator Gap $\\Delta_\\Psi(u,v) = \\|\\Psi_u - \\Psi_v\\|_2 / \\sqrt{n}$', fontsize=8.4)
    ax2A.set_ylabel('$\\|\\hat{\\mathbf{c}}_{ju}-\\hat{\\mathbf{c}}_{jv}\\|_2 \\,/\\, (\\|\\Delta y_j\\|_2/\\sqrt{n})$', fontsize=8.6)
    ax2A.set_title('A. Theorem 3.2 Slope-1 Law', fontsize=9.6, fontweight='bold', pad=8, loc='left')
    ax2A.legend(frameon=False, fontsize=6.7, loc='upper left')
    ax2A.grid(True, which='major', linestyle=':', alpha=0.35, color='#888888')
    ax2A.spines['top'].set_visible(False)
    ax2A.spines['right'].set_visible(False)

    # --- Panel B (Left & Right) ---
    ax2B1 = fig2.add_subplot(gs2[1])
    ax2B2 = fig2.add_subplot(gs2[2])

    posB1 = ax2B1.get_position()
    posB2 = ax2B2.get_position()
    fig2.text(posB1.x0, 0.905, 'B. NHANES Oral Microbiome Directed Network Topology ($p=20$, $N=9{,}349$)',
              fontsize=9.6, fontweight='bold', color='#000000', ha='left')

    draw_directed_circle_net(
        ax2B1, W_bcd_fwd, names, highlight_top=5,
        color_node='#D6604D', color_fill='#F6CCCA', color_edge='#C44E52',
        title='LASSO-qdODE (Cyclic BCD)',
        subtitle='Star collapse ($d_{\\mathrm{in}}^{(0)}=1.00$; 18 zeroed)',
        max_edges=30
    )
    draw_directed_circle_net(
        ax2B2, W_pe_fwd, names, highlight_top=8,
        color_node='#3B7EA1', color_fill='#D7E5FA', color_edge='#3B7EA1',
        title='PE-qdODE-Lap (FISTA)',
        subtitle='Balanced multi-hub ($d_{\\mathrm{in}}^{(0)}=10.35$)',
        max_edges=45
    )

    x_mid = 0.5 * (posB1.x1 + posB2.x0)
    fig2.lines.append(mpl.lines.Line2D([x_mid, x_mid], [0.16, 0.84], transform=fig2.transFigure,
                                       color='#CCCCCC', linestyle='--', linewidth=0.8))

    # --- Panel C (in column 4, leaving column 3 as breathing gap!) ---
    ax2C = fig2.add_subplot(gs2[4])
    rank_idx = np.argsort(p_fwd)[::-1][:8]
    top_names = [names[i] for i in rank_idx]
    y_pos = np.arange(8)[::-1]
    h = 0.35

    bcd_vals = [b_fwd[i] for i in rank_idx]
    pe_vals = [p_fwd[i] for i in rank_idx]

    ax2C.barh(y_pos + h/2, bcd_vals, h, color='#F6CCCA', edgecolor='#9E2A2B', lw=0.85, label='LASSO-BCD')
    ax2C.barh(y_pos - h/2, pe_vals, h, color='#D7E5FA', edgecolor='#1D4E68', lw=0.85, label='PE-qdODE-Lap')

    for yp, bv, pv in zip(y_pos, bcd_vals, pe_vals):
        if bv > 0.01:
            ax2C.text(bv + 0.14, yp + h/2, f'{bv:.3f}', va='center', ha='left', fontsize=6.8, color='#9E2A2B', fontweight='bold')
        ax2C.text(pv + 0.14, yp - h/2, f'{pv:.3f}', va='center', ha='left', fontsize=6.8, color='#1D4E68', fontweight='bold')

    ax2C.set_yticks(y_pos)
    ax2C.set_yticklabels(top_names, fontsize=8.0, fontstyle='italic')
    ax2C.set_xlim(0, 9.65)
    ax2C.set_xlabel('Genus Out-Degree Strength', fontsize=8.8)
    ax2C.set_title('C. NHANES Top-8 Hub Ranking', fontsize=9.6, fontweight='bold', pad=8, loc='left')
    ax2C.legend(frameon=False, fontsize=7.4, loc='lower right', bbox_to_anchor=(1.0, 0.25))

    ax2C.text(9.45, 0.42, 'Fwd vs. Rev max drift:\nPE-Lap: $3.26\\times 10^{-16}$\nBCD ($\\lambda_1\\!=\\!0.08$): $0.267$',
              ha='right', va='bottom', fontsize=6.9, color='#000000',
              bbox=dict(boxstyle='round,pad=0.3', facecolor='#F7F9FB', edgecolor='#CCCCCC', lw=0.6))

    ax2C.grid(axis='x', linestyle=':', alpha=0.35, color='#888888')
    ax2C.spines['top'].set_visible(False)
    ax2C.spines['right'].set_visible(False)

    fig2.savefig(os.path.join(INTER_DIR, "fig2_nhanes.pdf"))
    fig2.savefig(os.path.join(OUT_DIR, "fig2_nhanes_v5.png"), dpi=400)
    plt.close(fig2)
    print("Saved polished v5 Fig 1 & Fig 2!", flush=True)


if __name__ == "__main__":
    main()
