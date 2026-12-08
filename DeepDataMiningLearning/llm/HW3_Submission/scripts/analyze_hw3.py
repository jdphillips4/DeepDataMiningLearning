"""HW3: every table and figure for the report, from nanolm run directories only.

    python HW3_Submission/scripts/analyze_hw3.py            # writes HW3_Submission/results/{task1,sft,dpo,tax}/...

Inputs (defaults = where HW3_Submission/run_hw3.sh writes):
  outputs/nanolm/hw3/bpb/*/metrics.json                 (task 1, eval_bpb)
  outputs/nanolm/benchmarks/hw3_base/<model>/<group>/   (task 1, lm_eval results_*.json)
  outputs/nanolm/hw3/sft_rank/*/                        (task 3, metrics.json, eval_log.jsonl, samples_*.txt)
  outputs/nanolm/hw3/dpo_beta/*/                        (task 4)
  outputs/nanolm/benchmarks/hw3_tax/...                 (tasks 3-4, alignment tax)
Every section is skipped (with a message) if its runs are not there yet.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------ benchmark metadata
# primary metric per task (lm_eval key) and chance level
TASKS = {
    "arc_easy":      ("acc_norm,none", 0.25, "ARC-Easy"),
    "arc_challenge": ("acc_norm,none", 0.25, "ARC-Challenge"),
    "hellaswag":     ("acc_norm,none", 0.25, "HellaSwag"),
    "mmlu":          ("acc,none", 0.25, "MMLU"),
    "winogrande":    ("acc,none", 0.50, "WinoGrande"),
    "piqa":          ("acc_norm,none", 0.50, "PIQA"),
    "gsm8k":         ("exact_match,flexible-extract", 0.0, "GSM8K"),
}

# Published numbers (percent) and the setting they were measured in. Sources:
#  SmolLM2 model cards (HF), lighteval, zero-shot except GSM8K 5-shot, MMLU = cloze formulation,
#  ARC = average of Easy and Challenge.
#  Qwen2.5 blog / tech report Table: MMLU 5-shot, ARC-C 25-shot, HellaSwag 10-shot, WinoGrande 5-shot, GSM8K 4-shot.
#  Qwen3 tech report Table 8: MMLU 5-shot, GSM8K 4-shot CoT.
CARD = [
    # model, task, card value, card setting
    ("SmolLM2-135M", "hellaswag", 42.1, "0-shot, lighteval"),
    ("SmolLM2-135M", "arc_avg", 43.9, "0-shot, avg(E,C), lighteval"),
    ("SmolLM2-135M", "mmlu", 31.5, "0-shot cloze (scores answer text)"),
    ("SmolLM2-135M", "winogrande", 51.3, "0-shot"),
    ("SmolLM2-135M", "gsm8k", 1.4, "5-shot"),
    ("SmolLM2-360M", "hellaswag", 54.5, "0-shot, lighteval"),
    ("SmolLM2-360M", "arc_avg", 53.0, "0-shot, avg(E,C), lighteval"),
    ("SmolLM2-360M", "mmlu", 35.8, "0-shot cloze (scores answer text)"),
    ("SmolLM2-360M", "winogrande", 52.5, "0-shot"),
    ("SmolLM2-360M", "gsm8k", 3.2, "5-shot"),
    ("Qwen2.5-0.5B", "mmlu", 47.5, "5-shot, letter (MCF)"),
    ("Qwen2.5-0.5B", "arc_challenge", 35.6, "25-shot"),
    ("Qwen2.5-0.5B", "hellaswag", 52.1, "10-shot"),
    ("Qwen2.5-0.5B", "winogrande", 56.3, "5-shot"),
    ("Qwen2.5-0.5B", "gsm8k", 41.6, "4-shot"),
    ("Qwen3-0.6B-Base", "mmlu", 52.81, "5-shot"),
    ("Qwen3-0.6B-Base", "gsm8k", 59.59, "4-shot CoT"),
]


def se(p, n):
    return math.sqrt(p * (1 - p) / n) if n else float("nan")


def n_samples(res: dict, task: str) -> int:
    ns = res.get("n-samples", {})
    if task in ns:
        return int(ns[task].get("effective", ns[task].get("original", 0)))
    # groups (mmlu): sum over leaf subtasks
    return int(sum(v.get("effective", 0) for k, v in ns.items() if k.startswith(task + "_")))


def collect_bench(root: Path) -> pd.DataFrame:
    rows = []
    if not root.exists():
        return pd.DataFrame()
    for f in sorted(root.rglob("results_*.json")):
        model = f.relative_to(root).parts[0]
        res = json.loads(f.read_text())
        for task, (key, chance, label) in TASKS.items():
            m = res.get("results", {}).get(task)
            if not m or key not in m:
                continue
            p, n = float(m[key]), n_samples(res, task)
            rows.append({"model": model, "task": task, "label": label, "metric": key.split(",")[0],
                         "value": p, "n": n, "se": se(p, n), "chance": chance,
                         "z_vs_chance": (p - chance) / se(p, n) if n and se(p, n) > 0 else float("nan"),
                         "n_shot": res.get("n-shot", {}).get(task), "file": str(f)})
            if task.startswith("arc_"):    # keep acc too (cards differ in which they report)
                ka = "acc,none"
                if ka in m:
                    rows.append({"model": model, "task": task + "(acc)", "label": label + " acc", "metric": "acc",
                                 "value": float(m[ka]), "n": n, "se": se(float(m[ka]), n), "chance": chance,
                                 "z_vs_chance": (float(m[ka]) - chance) / se(float(m[ka]), n) if n else float("nan"),
                                 "n_shot": res.get("n-shot", {}).get(task), "file": str(f)})
    return pd.DataFrame(rows)


def md(df: pd.DataFrame, **kw) -> str:
    try:
        return df.to_markdown(**kw)
    except ImportError:
        return "```\n" + df.to_string() + "\n```"


# ------------------------------------------------------------------------------ task 1
def task1(args, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    txt = []
    # bpb
    bpb = []
    for f in sorted(Path(args.bpb).rglob("metrics.json")):
        m = json.loads(f.read_text())
        bpb.append({"model": m["name"], "hf": m["model"], "params_M": m["params"] / 1e6, "val_bpb": m["val_bpb"],
                    "bytes_per_token": m["bytes_per_token"], "loss_per_token": m["val_loss_per_token"],
                    "eval_docs": m["eval_docs"], "eval_bytes": m["eval_bytes"], "eval_min": m["eval_time_sec"] / 60})
    if bpb:
        bdf = pd.DataFrame(bpb).sort_values("val_bpb")
        bdf.to_csv(out / "bpb.csv", index=False)
        txt += ["## FineWeb bits-per-byte (200 val docs, 1024-token windows)", "", md(bdf, index=False, floatfmt=".4f"), ""]
    else:
        print(f"[task1] no bpb runs under {args.bpb}")

    df = collect_bench(Path(args.bench_base))
    if df.empty:
        print(f"[task1] no lm_eval results under {args.bench_base}")
        (out / "task1.md").write_text("\n".join(txt))
        return None, None
    df.to_csv(out / "benchmarks_long.csv", index=False)
    main = df[~df.task.str.endswith("(acc)")].copy()
    main["cell"] = main.apply(lambda r: f"{100 * r.value:.1f} ± {100 * r.se:.1f}" + ("" if abs(r.z_vs_chance) > 2 else " ~"), axis=1)
    wide = main.pivot(index="model", columns="label", values="cell")
    order = [TASKS[t][2] for t in TASKS if TASKS[t][2] in wide.columns]
    wide = wide[order]
    chance_row = {TASKS[t][2]: f"{100 * TASKS[t][1]:.0f}" for t in TASKS if TASKS[t][2] in wide.columns}
    n_row = {lab: str(int(main[main.label == lab].n.iloc[0])) for lab in order}
    wide.loc["*chance*"] = chance_row
    wide.loc["*n questions*"] = n_row
    txt += ["## Benchmarks (lm_eval, accuracy % ± SE = sqrt(p(1-p)/n); '~' = within 2 SE of chance)", "",
            "Metrics: ARC/HellaSwag acc_norm, MMLU/WinoGrande acc (0-shot), GSM8K exact match flexible-extract (5-shot).", "",
            md(wide), ""]
    # ARC acc vs acc_norm
    arc = df[df.task.str.startswith("arc_")].pivot_table(index="model", columns="label", values="value") * 100
    txt += ["ARC acc vs acc_norm (%):", "", md(arc.round(1)), ""]

    # model-card comparison
    comp = []
    for model, task, card, setting in CARD:
        mine = main[(main.model == model)]
        if task == "arc_avg":
            e, c = mine[mine.task == "arc_easy"], mine[mine.task == "arc_challenge"]
            if len(e) and len(c):
                v = (e.value.iloc[0] + c.value.iloc[0]) / 2
                s = math.sqrt(e.se.iloc[0] ** 2 + c.se.iloc[0] ** 2) / 2
                comp.append([model, "ARC avg(E,C) acc_norm", card, setting, 100 * v, 100 * s])
            continue
        r = mine[mine.task == task]
        if len(r):
            comp.append([model, TASKS[task][2], card, setting, 100 * r.value.iloc[0], 100 * r.se.iloc[0]])
    if comp:
        cdf = pd.DataFrame(comp, columns=["model", "benchmark", "card %", "card setting", "ours %", "ours SE"])
        cdf["ours − card"] = cdf["ours %"] - cdf["card %"]
        cdf["|diff|/SE"] = (cdf["ours − card"].abs() / cdf["ours SE"]).round(1)
        cdf.to_csv(out / "card_comparison.csv", index=False)
        txt += ["## Our numbers vs. model cards", "", "Ours: 0-shot log-likelihood (GSM8K 5-shot generative), limit 300 / 100.", "",
                md(cdf, index=False, floatfmt=".1f"), ""]

    plot_bench(main, out / "benchmarks.png", bpb_df=pd.DataFrame(bpb) if bpb else None)
    (out / "task1.md").write_text("\n".join(txt))
    print("\n".join(txt))
    return df, main


def plot_bench(main: pd.DataFrame, path: Path, bpb_df=None, title="Small models on 0-shot benchmarks (lm_eval)"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [TASKS[t][2] for t in TASKS if TASKS[t][2] in set(main.label)]
    models = list(dict.fromkeys(main.sort_values("model").model))
    if bpb_df is not None and len(bpb_df):
        rank = dict(zip(bpb_df.model, bpb_df.params_M))
        models.sort(key=lambda m: rank.get(m, 1e9))
    ncol = len(labels)
    fig, axes = plt.subplots(1, ncol, figsize=(2.3 * ncol + 1, 3.8), sharey=False)
    axes = np.atleast_1d(axes)
    cmap = plt.get_cmap("tab10")
    for ax, lab in zip(axes, labels):
        sub = main[main.label == lab].set_index("model")
        for i, m in enumerate(models):
            if m in sub.index:
                r = sub.loc[m]
                ax.bar(i, 100 * r.value, yerr=200 * r.se, capsize=3, color=cmap(i % 10), label=m)
        ch = 100 * sub.chance.iloc[0]
        ax.axhline(ch, color="k", ls="--", lw=1)
        ax.text(len(models) - 0.5, ch, " chance", va="bottom", ha="right", fontsize=7)
        ax.set_title(f"{lab} (n={int(sub.n.iloc[0])})", fontsize=9)
        ax.set_xticks([])
        ax.set_ylim(0, max(100 * sub.value.max() + 200 * sub.se.max() + 5, ch + 10))
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("accuracy (%) ± 2 SE")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(len(models), 4), fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------ fine-tuning runs
def load_ft(root: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(root.glob("*/metrics.json")):
        m = json.loads(f.read_text())
        m["run_dir"] = str(f.parent)
        meta = f.parent / "meta.json"
        if meta.exists():
            mj = json.loads(meta.read_text())
            m["git"] = (mj.get("git") or {}).get("commit", "") if isinstance(mj.get("git"), dict) else str(mj.get("git"))
            m["device_meta"] = mj.get("device")
        rows.append(m)
    return pd.DataFrame(rows)


def curves(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for _, r in df.iterrows():
        f = Path(r.run_dir) / "eval_log.jsonl"
        if f.exists() and f.stat().st_size:
            c = pd.read_json(f, lines=True)
            c["name"], c["seed"] = r["name"], r["seed"]
            parts.append(c)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def paired(df, metric, a, b):
    x = df[df.name == a].set_index("seed")[metric]
    y = df[df.name == b].set_index("seed")[metric]
    s = x.index.intersection(y.index)
    if len(s) < 2:
        return float("nan"), float("nan")
    d = (y.loc[s] - x.loc[s]).values
    if d.std(ddof=1) == 0:
        return float(d.mean()), float("nan")
    from scipy import stats
    t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
    return float(d.mean()), float(2 * stats.t.sf(abs(t), len(d) - 1))


def ms(x):
    return f"{x.mean():.4f} ± {x.std(ddof=1):.4f}" if len(x) > 1 else f"{x.mean():.4f}"


def samples_table(df, out_md: Path, title: str):
    """Before/after samples for the same prompts, side by side, from samples_before/after.txt."""
    def split(t):
        return {b.split("\n", 1)[0][4:].strip(): (b.split("\n", 1)[1].strip() if "\n" in b else "")
                for b in re.split(r"\n(?=### )", "\n" + t) if b.strip().startswith("###")}
    lines = [f"# {title}", ""]
    first = df.iloc[0]
    before = split((Path(first.run_dir) / "samples_before.txt").read_text())
    for prompt, b in before.items():
        lines += [f"## {prompt}", "", "**before** (shared by all runs: same base model, greedy):", "", "```", b[:900], "```", ""]
        for _, r in df.sort_values(["name", "seed"]).iterrows():
            f = Path(r.run_dir) / "samples_after.txt"
            if f.exists():
                a = split(f.read_text()).get(prompt, "")
                lines += [f"**after — {r['name']} seed {r['seed']}:**", "", "```", a[:900], "```", ""]
    out_md.write_text("\n".join(lines))


def sample_stats(df) -> pd.DataFrame:
    """Cheap, objective sample descriptors: length, stops-before-limit proxy, repeated prompt."""
    rows = []
    for _, r in df.iterrows():
        for which in ("before", "after"):
            f = Path(r.run_dir) / f"samples_{which}.txt"
            if not f.exists():
                continue
            blocks = [b for b in re.split(r"\n(?=### )", "\n" + f.read_text()) if b.strip()]
            for b in blocks:
                ans = b.split("\n", 1)[1] if "\n" in b else ""
                words = ans.split()
                rows.append({"name": r["name"], "seed": r["seed"], "when": which, "words": len(words),
                             "has_###": int("###" in ans), "markdown_bold": ans.count("**"),
                             "distinct_4gram_frac": len(set(zip(*[words[i:] for i in range(4)]))) / max(1, len(words) - 3)})
    return pd.DataFrame(rows)


def task3(args, out: Path):
    df = load_ft(Path(args.sft))
    if df.empty:
        print(f"[sft] no runs under {args.sft}")
        return
    out.mkdir(parents=True, exist_ok=True)
    df["rank"] = df.name.str.extract(r"(\d+)").astype(int)
    df["delta_nll"] = df.after_val_response_nll - df.before_val_response_nll
    df.to_csv(out / "summary.csv", index=False)
    g = df.groupby("name", sort=False)
    rows = []
    for name, d in sorted(g, key=lambda kv: kv[1]["rank"].iloc[0]):
        rows.append({"setting": name, "seeds": len(d), "trainable_M": d.trainable_params.iloc[0] / 1e6,
                     "before nll": ms(d.before_val_response_nll), "after nll": ms(d.after_val_response_nll),
                     "after ppl": f"{d.after_val_response_ppl.mean():.3f}",
                     "train min": f"{d.train_time_sec.mean() / 60:.1f}", "peak GB": f"{d.peak_mem_mb.mean() / 1024:.2f}"})
    t = pd.DataFrame(rows)
    names = list(t.setting)
    pt = []
    ref = "r16" if "r16" in names else names[0]
    for b in names:
        if b != ref:
            d, p = paired(df, "after_val_response_nll", ref, b)
            pt.append({"comparison": f"{b} − {ref}", "Δ after nll": f"{d:+.4f}", "paired p (n seeds)": f"{p:.3f}"})
    seed_sd = g.after_val_response_nll.std(ddof=1).median()
    text = ["# SFT study: LoRA rank (SmolLM2-360M, Alpaca 2000 ex., 250 steps x 16)", "",
            md(t, index=False), "", md(pd.DataFrame(pt), index=False), "",
            f"Seed noise floor (median within-setting std of after nll): {seed_sd:.4f} nats/token -> "
            f"differences below ~{2 * seed_sd:.4f} are 'not resolved'.", ""]
    st = sample_stats(df)
    if len(st):
        s2 = st.groupby(["when", "name"])[["words", "has_###", "markdown_bold", "distinct_4gram_frac"]].mean().round(2)
        text += ["Sample descriptors (mean over the 5 prompts and seeds; greedy, 128 new tokens):", "", md(s2), ""]
    (out / "sft.md").write_text("\n".join(text))
    print("\n".join(text))
    samples_table(df, out / "samples_before_after.md", "SFT: before/after samples (same prompts, greedy)")
    plot_ft_curves(df, "val_response_nll", "held-out answer loss (nats/token)", out / "sft_curves.png",
                   before_col="before_val_response_nll", xlabel_scale=args.sft_examples_per_step)


def plot_ft_curves(df, col, ylabel, path, before_col=None, xlabel_scale=16):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = curves(df)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (name, d) in enumerate(sorted(c.groupby("name"), key=lambda kv: kv[0])):
        if before_col:      # step 0 = before training
            b = df[df.name == name][["seed", before_col]].rename(columns={before_col: col})
            b["step"] = 0
            d = pd.concat([b, d[["seed", "step", col]]])
        m = d.groupby("step")[col].agg(["mean", "std", "count"]).reset_index()
        ax.errorbar(m.step * xlabel_scale, m["mean"], yerr=m["std"].fillna(0), marker="o", ms=3, capsize=2,
                    label=f"{name} ({int(m['count'].max())} seeds)")
    ax.set_xlabel("training examples seen")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def task4(args, out: Path):
    df = load_ft(Path(args.dpo))
    if df.empty:
        print(f"[dpo] no runs under {args.dpo}")
        return
    out.mkdir(parents=True, exist_ok=True)
    df["beta"] = df.name.str.extract(r"([\d.]+)$").astype(float)
    df["after_logratio_margin"] = df.after_val_reward_margin / df.beta     # margin / beta
    df.to_csv(out / "summary.csv", index=False)
    rows = []
    for beta, d in df.groupby("beta"):
        n = int(d.n_val_examples.iloc[0])
        acc = d.after_val_reward_acc
        rows.append({"beta": beta, "seeds": len(d), "reward acc": ms(acc),
                     "SE (binomial, n pairs)": f"{se(acc.mean(), n):.3f}",
                     "z vs 0.5": f"{(acc.mean() - 0.5) / se(0.5, n):.1f}",
                     "margin (β·Δ)": ms(d.after_val_reward_margin), "Δ log-ratio = margin/β": ms(d.after_logratio_margin),
                     "policy prefers chosen: before→after": f"{d.before_val_policy_prefers_chosen.mean():.3f} → {d.after_val_policy_prefers_chosen.mean():.3f}",
                     "train min": f"{d.train_time_sec.mean() / 60:.1f}"})
    t = pd.DataFrame(rows)
    text = ["# DPO β sweep (SmolLM2-135M-Instruct, LoRA r16, 800 UltraFeedback pairs, 50 steps x 8)", "",
            md(t, index=False), "",
            "reward acc counts ties (|margin|<1e-3) as 0.5. The margin is β times the policy-vs-reference log-ratio "
            "difference, so it grows with β by construction; compare Δ log-ratio across β.", ""]
    st = sample_stats(df)
    if len(st):
        s2 = st.groupby(["when", "name"])[["words", "markdown_bold", "distinct_4gram_frac"]].mean().round(2)
        text += ["Sample descriptors (mean over prompts and seeds):", "", md(s2), ""]
    (out / "dpo.md").write_text("\n".join(text))
    print("\n".join(text))
    samples_table(df, out / "samples_before_after.md", "DPO: before/after samples (same prompts, greedy)")
    plot_dpo(df, out / "dpo.png", args.dpo_pairs_per_step)


def plot_dpo(df, path, per_step):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = curves(df)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, d in sorted(c.groupby("name"), key=lambda kv: float(re.findall(r"[\d.]+$", kv[0])[0])):
        beta = float(re.findall(r"[\d.]+$", name)[0])
        b = df[df.name == name]
        start = pd.DataFrame({"seed": b.seed, "step": 0, "val_reward_acc": b.before_val_reward_acc,
                              "val_reward_margin": b.before_val_reward_margin})
        d = pd.concat([start, d])
        for ax, col, div in ((axes[0], "val_reward_acc", 1), (axes[1], "val_reward_margin", 1), (axes[2], "val_reward_margin", beta)):
            m = (d.assign(v=d[col] / div)).groupby("step").v.agg(["mean", "std"]).reset_index()
            ax.errorbar(m.step * per_step, m["mean"], yerr=m["std"].fillna(0), marker="o", ms=3, capsize=2, label=f"β={beta:g}")
    n = int(df.n_val_examples.iloc[0])
    axes[0].axhline(0.5, color="k", ls="--", lw=1)
    axes[0].axhspan(0.5 - 2 * se(0.5, n), 0.5 + 2 * se(0.5, n), color="grey", alpha=0.15, label="chance ± 2 SE")
    axes[0].set_ylabel(f"held-out reward accuracy (n={n} pairs)")
    axes[1].set_ylabel("held-out mean reward margin β·Δ")
    axes[2].set_ylabel("margin / β  (policy-vs-ref log-ratio gap, nats)")
    for ax in axes:
        ax.set_xlabel("preference pairs seen")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def tax(args, out: Path, base_main):
    t = collect_bench(Path(args.bench_tax))
    if t.empty:
        print(f"[tax] no results under {args.bench_tax}")
        return
    out.mkdir(parents=True, exist_ok=True)
    t = t[~t.task.str.endswith("(acc)")]
    allr = pd.concat([base_main[base_main.model == "SmolLM2-135M"], t]) if base_main is not None else t
    allr.to_csv(out / "tax_long.csv", index=False)
    lines = ["# Alignment tax: same questions as task 1 (0-shot, limit 300)", ""]
    for ref, prefix in (("SmolLM2-135M", "SmolLM2-135M+"), ("SmolLM2-135M-Instruct", "SmolLM2-135M-Inst+")):
        r0 = allr[allr.model == ref].set_index("task")
        if r0.empty:
            continue
        rows = []
        for m in sorted(set(allr.model)):
            if not m.startswith(prefix):
                continue
            r1 = allr[allr.model == m].set_index("task")
            for task in r0.index.intersection(r1.index):
                d = r1.loc[task, "value"] - r0.loc[task, "value"]
                s = math.hypot(r1.loc[task, "se"], r0.loc[task, "se"])   # unpaired (conservative: same questions)
                rows.append({"model": m, "benchmark": TASKS[task][2], "base %": 100 * r0.loc[task, "value"],
                             "tuned %": 100 * r1.loc[task, "value"], "Δ points": 100 * d, "SE(Δ) unpaired": 100 * s,
                             "resolved (|Δ|>2SE)": "yes" if abs(d) > 2 * s else "no"})
        if rows:
            lines += [f"## {ref}", "", md(pd.DataFrame(rows), index=False, floatfmt=".1f"), ""]
    lines += ["SE(Δ) treats the two accuracies as independent; because the questions are identical the true "
              "SE of the paired difference is smaller (use --log_samples + McNemar for a sharper test)."]
    (out / "tax.md").write_text("\n".join(lines))
    print("\n".join(lines))
    plot_bench(allr, out / "tax.png", title="Benchmarks before vs. after SFT / DPO (0-shot, ±2 SE)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bpb", default="outputs/nanolm/hw3/bpb")
    ap.add_argument("--bench-base", default="outputs/nanolm/benchmarks/hw3_base")
    ap.add_argument("--bench-tax", default="outputs/nanolm/benchmarks/hw3_tax")
    ap.add_argument("--sft", default="outputs/nanolm/hw3/sft_rank")
    ap.add_argument("--dpo", default="outputs/nanolm/hw3/dpo_beta")
    ap.add_argument("--sft-examples-per-step", type=int, default=16)   # batch_size x grad_accum (P2)
    ap.add_argument("--dpo-pairs-per-step", type=int, default=8)       # batch_size x grad_accum (P3)
    ap.add_argument("--out", default="HW3_Submission/results")
    args = ap.parse_args()
    out = Path(args.out)
    _, base_main = task1(args, out / "task1")
    task3(args, out / "sft")
    task4(args, out / "dpo")
    tax(args, out / "tax", base_main)
    print(f"\n[analyze_hw3] wrote {out}/")


if __name__ == "__main__":
    main()
