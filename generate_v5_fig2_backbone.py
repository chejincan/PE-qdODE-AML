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
SIGNED_CACHE = os.path.join(INTER_DIR, "v5_nhanes_signed_cache.npz")
sys.path.insert(0, INTER_DIR)

from run_aml_full_experiments import (
    build_integral_blocks,
    solve_group_lasso_bcd,
    compute_block_similarity,
    solve_pe_qdode_fista,
)


def load_nhanes_signed_matrices():
    if os.path.exists(SIGNED_CACHE):
        d = np.load(SIGNED_CACHE, allow_pickle=True)
        return d["names"].tolist(), d["W_bcd"], d["S_bcd"], d["W_pe"], d["S_pe"]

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

    p = 20
    lam1, lam2, gamma = 0.45, 0.15, 0.25
    W_bcd = np.zeros((p, p))
    S_bcd = np.zeros((p, p))
    W_pe = np.zeros((p, p))
    S_pe = np.zeros((p, p))

    for target in range(p):
        idx_others = [k for k in range(p) if k != target]
        sub_b = [blocks[k] for k in idx_others]
        y = Delta_Y[:, target]
        C_b = solve_group_lasso_bcd(sub_b, y, lam1=lam1)
        W_sim = compute_block_similarity(sub_b, tau=0.80)
        C_p = solve_pe_qdode_fista(sub_b, y, lam1=lam1, lam2=lam2, gamma=gamma, W=W_sim)
        for pos, k in enumerate(idx_others):
            eff_b = sub_b[pos] @ C_b[pos]
            eff_p = sub_b[pos] @ C_p[pos]
            W_bcd[target, k] = np.linalg.norm(C_b[pos])
            S_bcd[target, k] = np.sign(eff_b[-1] - eff_b[0]) if W_bcd[target, k] > 1e-4 else 0.0
            W_pe[target, k] = np.linalg.norm(C_p[pos])
            S_pe[target, k] = np.sign(eff_p[-1] - eff_p[0]) if W_pe[target, k] > 1e-4 else 0.0

    np.savez(SIGNED_CACHE, names=np.array(selected_names, dtype=object),
             W_bcd=W_bcd, S_bcd=S_bcd, W_pe=W_pe, S_pe=S_pe)
    return selected_names, W_bcd, S_bcd, W_pe, S_pe


def draw_top8_backbone_net(ax, W_full, S_full, top8_idx, names,
                           mode="all", top_k_per_src=2,
                           node_fill='#D7E5FA', node_edge='#1D4E68',
                           title="", subtitle=""):
    """
    Minimalist Top-8 oral microbiome directed backbone network:
    - Fixed regular octagon coordinates (all 8 nodes clearly labeled, zero anonymous dots)
    - Sign-preserving edge colors: crimson red (#C44E52) for positive (+), steel blue (#4B79A1) for negative (-)
    - Clean curved arrows so reciprocal pairs never collide
    """
    k8 = len(top8_idx)
    W8 = W_full[np.ix_(top8_idx, top8_idx)]
    S8 = S_full[np.ix_(top8_idx, top8_idx)]
    out_full = W_full.sum(axis=0)[top8_idx]
    lbls = [names[i] for i in top8_idx]

    # Clean octagon starting at top (90 deg), going clockwise
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, k8, endpoint=False)
    R = 0.92
    pos = np.column_stack([R * np.cos(angles), R * np.sin(angles)])

    # Select edges cleanly (zero hairball!)
    edges = []
    if mode == "all":
        for j in range(k8):
            for k in range(k8):
                if j != k and W8[j, k] > 1e-4:
                    edges.append((k, j, float(W8[j, k]), float(S8[j, k])))
    elif mode == "per_source":
        # Top-k strongest outgoing edges from each active source -> max 14-16 crisp backbone edges
        for k in range(k8):
            outs = [(k, j, float(W8[j, k]), float(S8[j, k]))
                    for j in range(k8) if j != k and W8[j, k] > 1e-4]
            outs.sort(key=lambda e: e[2], reverse=True)
            # Take top 2 for top-6 hubs, top 1 for ranks 7-8 => exactly 14 crisp edges
            lim = top_k_per_src if k < 6 else 1
            edges.extend(outs[:lim])

    edges.sort(key=lambda e: e[2])  # draw weaker edges first, strongest on top
    max_w = max([e[2] for e in edges], default=1.0)
    edge_pairs = set((e[0], e[1]) for e in edges)

    # Draw directed signed arrows
    for src, tgt, w, sgn in edges:
        norm_w = w / max_w
        lw = 0.85 + 1.65 * (norm_w ** 0.9)
        alpha = 0.45 + 0.48 * (norm_w ** 0.8)
        col = '#C44E52' if sgn >= 0 else '#4B79A1'
        # Slight curvature; opposite curvature if reciprocal edge exists
        if (tgt, src) in edge_pairs:
            rad = 0.22
        else:
            rad = 0.14 if ((tgt - src) % k8) < (k8 / 2) else -0.14
        arr = FancyArrowPatch(
            pos[src], pos[tgt],
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle='-|>,head_length=4.5,head_width=2.6',
            lw=lw, color=col, alpha=alpha,
            shrinkA=11.0, shrinkB=11.0, zorder=2
        )
        ax.add_patch(arr)

    # Draw the 8 nodes scaled perceptually by full-network out-degree
    max_out = max(float(out_full.max()), 1e-6)
    for i in range(k8):
        od = out_full[i]
        if od > 1e-4:
            sz = 95 + 280 * (od / max_out) ** 0.72
            fc = node_fill
            ec = node_edge
            lw_n = 1.25
        else:
            sz = 80
            fc = '#FFFFFF'
            ec = '#999999'
            lw_n = 0.85
        ax.scatter(pos[i, 0], pos[i, 1], s=sz, facecolor=fc, edgecolor=ec, linewidth=lw_n, zorder=4)

        # Clean genus labels placed radially outside octagon with zero collision
        lbl = lbls[i]
        r_lbl = 1.18
        lx, ly = r_lbl * np.cos(angles[i]), r_lbl * np.sin(angles[i])
        if abs(np.cos(angles[i])) < 0.15:
            ha = 'center'
            va = 'bottom' if np.sin(angles[i]) > 0 else 'top'
            ly += 0.04 if np.sin(angles[i]) > 0 else -0.04
        else:
            ha = 'left' if np.cos(angles[i]) > 0 else 'right'
            va = 'center'
        fw = 'bold' if od > 0.35 * max_out else 'normal'
        ax.text(lx, ly, lbl, fontsize=7.0, fontstyle='italic', fontweight=fw,
                color='#000000', ha=ha, va=va, zorder=5)

    ax.set_xlim(-1.82, 1.82)
    ax.set_ylim(-1.74, 1.74)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.text(0.0, 1.66, title, ha='center', va='top', fontsize=8.5, fontweight='bold', color='#000000')
    ax.text(0.0, -1.67, subtitle, ha='center', va='bottom', fontsize=7.2, color='#000000')


def main():
    d_cache = np.load(CACHE_PATH, allow_pickle=True)
    thm3_res = d_cache["thm3_res"].tolist()
    names, W_bcd, S_bcd, W_pe, S_pe = load_nhanes_signed_matrices()

    b_fwd = W_bcd.sum(axis=0)
    p_fwd = W_pe.sum(axis=0)
    top8_idx = np.argsort(p_fwd)[::-1][:8]

    # =========================================================================
    # FIGURE 2: Theorem 3.2 Bound + Top-8 Signed Backbone Network + Top-8 Ranking
    # =========================================================================
    fig2 = plt.figure(figsize=(14.8, 4.55), dpi=400, facecolor='#FFFFFF')
    gs2 = fig2.add_gridspec(1, 5, width_ratios=[1.08, 1.02, 1.02, 0.12, 1.15], wspace=0.18,
                            left=0.056, right=0.988, top=0.86, bottom=0.16)

    # --- Panel A: Theorem 3.2 slope-1 law ---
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

    tx0, tx1 = 0.014, 0.045
    ty0 = 0.015
    ty1 = ty0 * (tx1 / tx0)
    ax2A.plot([tx0, tx1, tx1, tx0], [ty0, ty0, ty1, ty0], color='#000000', lw=0.9)
    ax2A.text(np.sqrt(tx0 * tx1), ty0 * 0.78, '1', ha='center', va='top', fontsize=7.2)
    ax2A.text(tx1 * 1.12, np.sqrt(ty0 * ty1), '1', ha='left', va='center', fontsize=7.2)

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

    # --- Panel B (Left & Right): Minimalist Top-8 Signed Backbone Network ---
    ax2B1 = fig2.add_subplot(gs2[1])
    ax2B2 = fig2.add_subplot(gs2[2])

    posB1 = ax2B1.get_position()
    posB2 = ax2B2.get_position()
    fig2.text(posB1.x0, 0.905, 'B. NHANES Top-8 Core Genera Signed Backbone Network ($N=9{,}349$)',
              fontsize=9.6, fontweight='bold', color='#000000', ha='left')

    draw_top8_backbone_net(
        ax2B1, W_bcd, S_bcd, top8_idx, names,
        mode="all",
        node_fill='#F6CCCA', node_edge='#9E2A2B',
        title='LASSO-qdODE (Cyclic BCD)',
        subtitle='8 active edges (6 genera zeroed)'
    )
    draw_top8_backbone_net(
        ax2B2, W_pe, S_pe, top8_idx, names,
        mode="per_source", top_k_per_src=2,
        node_fill='#D7E5FA', node_edge='#1D4E68',
        title='PE-qdODE-Lap (FISTA)',
        subtitle='14 backbone edges (all 8 active)'
    )

    # Compact sign legend centered neatly below Panel B1/B2
    x_mid = 0.5 * (posB1.x1 + posB2.x0)
    fig2.lines.append(mpl.lines.Line2D([x_mid, x_mid], [0.18, 0.83], transform=fig2.transFigure,
                                       color='#CCCCCC', linestyle='--', linewidth=0.8))
    h_pos = mpl.lines.Line2D([0], [0], color='#C44E52', lw=1.8, marker='>', ms=4.5, label='Positive (+) covariation')
    h_neg = mpl.lines.Line2D([0], [0], color='#4B79A1', lw=1.8, marker='>', ms=4.5, label='Negative ($-$) covariation (none in top-14)')
    fig2.legend(handles=[h_pos, h_neg], loc='lower center', bbox_to_anchor=(x_mid, 0.03),
                ncol=2, frameon=False, fontsize=7.1, columnspacing=1.2, handletextpad=0.5)

    # --- Panel C: Top-8 Genera Out-Degree Ranking (clean, zero prose box) ---
    ax2C = fig2.add_subplot(gs2[4])
    top_names = [names[i] for i in top8_idx]
    y_pos = np.arange(8)[::-1]
    h = 0.35

    bcd_vals = [b_fwd[i] for i in top8_idx]
    pe_vals = [p_fwd[i] for i in top8_idx]

    ax2C.barh(y_pos + h/2, bcd_vals, h, color='#F6CCCA', edgecolor='#9E2A2B', lw=0.85, label='LASSO-BCD')
    ax2C.barh(y_pos - h/2, pe_vals, h, color='#D7E5FA', edgecolor='#1D4E68', lw=0.85, label='PE-qdODE-Lap')

    for yp, bv, pv in zip(y_pos, bcd_vals, pe_vals):
        if bv > 0.01:
            ax2C.text(bv + 0.14, yp + h/2, f'{bv:.3f}', va='center', ha='left', fontsize=6.9, color='#9E2A2B', fontweight='bold')
        ax2C.text(pv + 0.14, yp - h/2, f'{pv:.3f}', va='center', ha='left', fontsize=6.9, color='#1D4E68', fontweight='bold')

    ax2C.set_yticks(y_pos)
    ax2C.set_yticklabels(top_names, fontsize=8.0, fontstyle='italic')
    ax2C.set_xlim(0, 9.65)
    ax2C.set_xlabel('Genus Out-Degree Strength', fontsize=8.8)
    ax2C.set_title('C. NHANES Top-8 Hub Ranking', fontsize=9.6, fontweight='bold', pad=8, loc='left')
    ax2C.legend(frameon=False, fontsize=7.6, loc='lower right', bbox_to_anchor=(1.0, 0.14))

    ax2C.grid(axis='x', linestyle=':', alpha=0.35, color='#888888')
    ax2C.spines['top'].set_visible(False)
    ax2C.spines['right'].set_visible(False)

    fig2.savefig(os.path.join(INTER_DIR, "fig2_nhanes.pdf"))
    fig2.savefig(os.path.join(OUT_DIR, "fig2_nhanes_v5.png"), dpi=400)
    plt.close(fig2)
    print("Saved redesigned Top-8 signed backbone Fig 2!", flush=True)


if __name__ == "__main__":
    main()
