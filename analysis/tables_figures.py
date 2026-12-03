"""The tables and figures of the paper, from results/ (and, for Table 1, the split files).

    python -m analysis.tables_figures   ->  paper/tables/*.tex, paper/figures/*.pdf

  Table 1  data           Table 2  main_results   Table 3  gap_closed   Table 4  handoff_short
  Table 5  dev_size_short Table 6  fewshot        Figure 1 by_domain    Figure 2 risk_coverage
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from moocllm import config, data

RES = config.RESULTS_DIR
TABLES, FIGURES = config.ROOT / "paper" / "tables", config.ROOT / "paper" / "figures"
DIMS = config.DIMS
COLUMNS = [("stanford", d) for d in DIMS] + [("upenn", "urgency")]
DOMAINS = ["Education", "Humanities", "Medicine"]
QWEN, OLMO = "qwen9b_fewshot_test_dist", "olmo7b_fewshot_test_dist"


def num(x):
    if x is None or pd.isna(x):
        return "--"
    return "0.00" if round(x, 2) == 0 else f"{x:.2f}".replace("-", "$-$")


def line(*cells):
    return " & ".join(c if isinstance(c, str) else num(c) for c in cells) + r" \\"


def save(name, lines):
    (TABLES / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- tables
def table_data():
    st, up = data.load_split("stanford"), data.load_split("upenn")
    lines = []
    for name, g in [(f"Stanford -- {dom}", st[st["domain"] == dom]) for dom in DOMAINS] + [("Stanford total", st)]:
        lines.append(line(name, str(g["course"].nunique()), *(f"{(g['split'] == s).sum():,}" for s in ("train", "dev", "test")),
                          *((g[d] > config.MIDPOINT).mean() for d in DIMS)))
    lines.append(line("UPenn (urgency only)", str(up["course"].nunique()), "--", "--", f"{len(up):,}", (up["urgency"] > config.MIDPOINT).mean(), "--", "--"))
    save("data", lines)


def table_main():
    sup, st = RES / "supervised", RES / "stanford"
    runs = pd.read_csv(st / "agreement.csv").query("coder.str.contains('_test_')").assign(dataset="stanford")
    agree = pd.concat([pd.read_csv(sup / "agreement.csv"), runs]).set_index(["dataset", "coder", "dim", "label"]).sort_index()
    auc = pd.read_csv(sup / "ranking.csv").set_index(["dataset", "coder"])["auc"]
    t = pd.read_csv(sup / "triage.csv")
    read = t[t["budget"] == 5].set_index(["dataset", "coder"])["recall"].to_dict()
    read |= {(ds, "qwen9b"): g["llm_recall"].iloc[0] for ds, g in t[t["budget"] == 5].groupby("dataset")}
    t = pd.read_csv(st / "triage.csv")
    read |= {("stanford", c): r for c, r in t[t["budget"] == 5].set_index("coder")["recall"].items() if "_test_" in c}

    def row(name, coder, upenn=True):
        a = lambda ds, d, label, m: agree.loc[(ds, coder, d, label), m]  # noqa: E731
        cells = [a("stanford", "urgency", "raw", "alpha"), *(a("stanford", d, "quantile", "alpha") for d in DIMS),
                 a("stanford", "urgency", "quantile", "f1_pos"), read["stanford", coder]]
        cells += [a("upenn", "urgency", "quantile", "alpha"), a("upenn", "urgency", "quantile", "f1_pos"), auc["upenn", coder],
                  read["upenn", coder]] if upenn else [None] * 4
        return line(name, *cells)

    heading = r"\multicolumn{11}{l}{\emph{%s}} \\"
    save("main_results", [  # the first group heading is in the paper: \multicolumn cannot directly follow \input
        row("Qwen, zero-shot", "stanford_qwen9b_zeroshot_test_dist", False),
        row("Qwen, few-shot", "qwen9b"),
        row("Qwen, few-shot, 5 samples", "stanford_qwen9b_fewshot_test_samples", False),
        row("OLMo, zero-shot", "stanford_olmo7b_zeroshot_test_dist", False),
        row("OLMo, few-shot", "olmo7b"),
        heading % "Supervised, trained on the same 500 posts",
        row("TF-IDF", "tfidf_500"), row("Embeddings", "emb_500"),
        heading % "Supervised, trained on 26,104 Stanford posts",
        row("TF-IDF", "tfidf"), row("Embeddings", "emb"), row("RoBERTa", "roberta"),
        heading % "Supervised, trained without the test post's domain",
        row("TF-IDF", "tfidf_lodo", False), row("Embeddings", "emb_lodo", False), row("RoBERTa", "roberta_lodo", False)])


def table_gap_closed():
    gap = {ds: pd.read_csv(RES / ds / "selective.csv").set_index(["coder", "dim", "signal"])["gap_closed"] for ds in ("stanford", "upenn")}

    def row(model, name, run, signal):
        return line(model, name, *(gap[ds].get((f"{ds}_{run}", d, signal)) for ds, d in COLUMNS))

    samples = "qwen9b_fewshot_test_samples"
    save("gap_closed", [
        row("Qwen", "Top probability", QWEN, "max_prob"),
        row("", "Entropy", QWEN, "neg_entropy"),
        row("", "Standard deviation", QWEN, "neg_spread"),
        row("", "Self-consistency (5 samples)", samples, "self_consistency"),
        row("", "Stated confidence (5 samples)", samples, "verbalised"),
        row("", "Development error by label", QWEN, "dev_label_error"),
        row("", "Learned error model", QWEN, "dev_learned"), r"\midrule",
        row("OLMo", "Top probability", OLMO, "max_prob"),
        row("", "Development error by label", OLMO, "dev_label_error"),
        row("", "Learned error model", OLMO, "dev_learned")])


def table_handoff():
    h = pd.read_csv(RES / "handoff" / "handoff.csv")
    h = h[h["model"] == "qwen9b"].set_index(["dataset", "dim", "signal"])
    names = {"random": "Random order", "trivial": "Trivial rule", "max_prob": "Top probability", "dev_label_error": "Dev. error by label"}
    order = [("stanford", "urgency"), ("upenn", "urgency"), ("stanford", "confusion"), ("stanford", "sentiment")]
    save("handoff_short", [line(name, *(h.loc[(ds, d, s), c] for ds, d in order for c in ("kept_alpha", "pos_to_human", "combined_alpha")))
                           for s, name in names.items()])


def table_label_budget():
    R = pd.read_csv(RES / "label_budget" / "repeats.csv").set_index(["n", "dataset", "dim"]).sort_index()
    lines = []
    for title, col in (("Qwen, $\\alpha$", "alpha"), ("Embeddings, $\\alpha$", "alpha_emb"), ("Qwen, gap closed", "gap_by_label")):
        lines += [r"\midrule"] if lines else []
        for i, n in enumerate((50, 100, 200, 500, 1000)):
            v = [R.loc[(n, ds, d), col] for ds, d in COLUMNS]
            lines.append(line("" if i else title, f"{n:,}", *(f"{num(x.median())} [{num(x.quantile(.05))}, {num(x.quantile(.95))}]" for x in v)))
    save("dev_size_short", lines)


def table_fewshot():
    R = pd.read_csv(RES / "fewshot_sets" / "results.csv").set_index(["set", "dataset", "dim"])
    t = pd.read_csv(RES / "fewshot_sets" / "triage.csv")
    read = t[(t["dataset"] == "upenn") & (t["budget"] == 5)].groupby("set")["llm_recall"].first()
    lines = []
    for k in (1, 2, 3):
        s, u = R.loc[(k, "stanford", "urgency")], R.loc[(k, "upenn", "urgency")]
        lines.append(line(f"Set {k}" + (" (main results)" if k == 1 else ""), *(R.loc[(k, "stanford", d), "alpha"] for d in DIMS),
                          s["gap_max_prob"], s["gap_dev_label_error"], u["alpha"], read[k], u["gap_max_prob"], u["gap_dev_label_error"]))
    save("fewshot", lines)


# ---------------------------------------------------------------- figures
NAVY, GREY, BROWN, LIGHT = "#1f4e9a", "#7f7f7f", "#a0522d", "#bfbfbf"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9,
                     "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
                     "mathtext.fontset": "stix", "legend.fontsize": 7.5})


def save_figure(fig, axs, name, ncol, height):
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, height))
    fig.tight_layout(w_pad=0.7)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def figure_by_domain():
    a = pd.read_csv(RES / "stanford" / "agreement_by_domain.csv").set_index(["coder", "dim", "domain"])["alpha"]
    series = [(f"stanford_{QWEN}", NAVY, "o", "Qwen3.5-9B, few-shot, probabilities"), (f"stanford_{OLMO}", BROWN, "s", "OLMo-3-7B, few-shot, probabilities"),
              ("tfidf", GREY, "^", "TF-IDF + ridge (in-domain)"), ("tfidf_lodo", LIGHT, "v", "TF-IDF + ridge (unseen domain)")]
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.2), sharey=True)
    x = np.arange(3)
    for ax, d in zip(axs, DIMS):
        ax.scatter(x, [config.HUMAN_ALPHA[dom][d] for dom in DOMAINS], marker="_", s=260, color="black", lw=2, label="Best human pair", zorder=3)
        for k, (coder, colour, marker, name) in enumerate(series):
            ax.scatter(x + (k - 2) * 0.09, [a[coder, d, dom] for dom in DOMAINS], color=colour, marker=marker, s=18, label=name, zorder=2)
        ax.axhline(0, color=LIGHT, lw=0.6)
        ax.set_xticks(x, ["Educ.", "Human.", "Med."])
        ax.set_title(d.capitalize(), fontsize=9)
    axs[0].set_ylabel(r"Krippendorff's $\alpha$")
    save_figure(fig, axs, "by_domain", 3, 1.16)


def figure_risk_coverage():
    curves = pd.read_csv(RES / "stanford" / "risk_coverage.csv").set_index(["coder", "dim", "signal"]).sort_index()
    qwen = f"stanford_{QWEN}"
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.2), sharex=True)
    for ax, d in zip(axs, DIMS):
        ax.axhline(curves.loc[(qwen, d, "max_prob"), "mae"].iloc[-1], color=LIGHT, lw=1, ls="--", label="Random order")
        for coder, signal, colour, style, width, name in (
                (qwen, "max_prob", GREY, "-", 1.3, "LLM top probability"), (qwen, "dev_learned", NAVY, "-", 1.3, "LLM dev-learned error"),
                (qwen, "oracle", "black", ":", 1.3, "Oracle"), ("tfidf", "dev_learned", BROWN, "-.", 1.0, "TF-IDF dev-learned error")):
            g = curves.loc[(coder, d, signal)]
            ax.plot(g["coverage"], g["mae"], color=colour, ls=style, lw=width, label=name)
        ax.set_title(d.capitalize(), fontsize=9)
        ax.set_xlabel("Coverage")
        ax.set_ylim(bottom=0)
    axs[0].set_ylabel("MAE on posts kept")
    save_figure(fig, axs, "risk_coverage", 5, 1.1)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for f in (table_data, table_main, table_gap_closed, table_handoff, table_label_budget, table_fewshot, figure_by_domain, figure_risk_coverage):
        f()
    print("Wrote", TABLES, "and", FIGURES)


if __name__ == "__main__":
    main()
