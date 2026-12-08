"""HW3 task 2: (a) does our scorer agree with lm_eval per question? (b) what changes if acc_norm divides
by the number of TOKENS instead of CHARACTERS?

    # 1. our scorer (the library's own command, unchanged)
    python -m nanolm.benchmarks crosscheck HuggingFaceTB/SmolLM2-360M --limit 300
    # 2. the matching lm_eval command (same split, same 300 questions, fp32, per-sample log)
    python -m lm_eval --model hf --model_args pretrained=HuggingFaceTB/SmolLM2-360M,dtype=float32 \
        --tasks arc_easy --num_fewshot 0 --limit 300 --batch_size 8 --log_samples \
        --output_path outputs/nanolm/hw3/crosscheck/lm_eval --seed 1234
    # 3. this script: one forward pass per choice, all normalizations, flips, per-question agreement
    python HW3_Submission/scripts/norm_flip.py HuggingFaceTB/SmolLM2-360M --limit 300 \
        --lm-eval-dir outputs/nanolm/hw3/crosscheck/lm_eval

`mc_scores` is `nanolm.benchmarks.mc_accuracy` with the arg-max taken out, so the SAME log-likelihoods
are normalized four ways (raw / chars / tokens / bytes) and the flips are exactly attributable to the
normalization. --verify also calls the untouched library mc_accuracy and asserts identical acc/acc_norm.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import os
import sys

# make `nanolm` importable when run as HW3_Submission/scripts/norm_flip.py from DeepDataMiningLearning/llm
sys.path[:0] = [os.getcwd(), str(Path(__file__).resolve().parents[2])]


def mc_scores(model, tok, items, device):
    """Per item and choice: summed log-likelihood of the choice tokens + three length measures."""
    import torch
    rows = []
    model.eval()
    for it in items:
        per = []
        n_ctx = len(tok(it["context"], add_special_tokens=False)["input_ids"])
        for ch in it["choices"]:
            full = tok(it["context"] + ch, add_special_tokens=False)["input_ids"]
            ids = torch.tensor([full], device=device)
            with torch.no_grad():
                logp = model(ids).logits.float().log_softmax(-1)[0, n_ctx - 1:-1]
            s = logp.gather(-1, ids[0, n_ctx:, None]).sum().item()
            per.append({"ll": s,
                        "chars": len(ch.lstrip(" ")),                    # lm_eval acc_norm definition
                        "tokens": len(full) - n_ctx,                     # the tokens actually scored
                        "bytes": len(ch.encode("utf-8"))})               # lm_eval acc_bytes style
        rows.append({"choices": per, "label": it["label"]})
    return rows


def argmax(xs):
    return max(range(len(xs)), key=xs.__getitem__)


def decide(rows, norm):
    out = []
    for r in rows:
        if norm == "raw":
            sc = [c["ll"] for c in r["choices"]]
        else:
            sc = [c["ll"] / c[norm] for c in r["choices"]]
        out.append(argmax(sc))
    return out


def load_lm_eval_samples(d: str):
    files = sorted(Path(d).rglob("samples_arc_easy*.jsonl"))
    if not files:
        return None
    out = {}
    for line in files[-1].read_text().splitlines():
        s = json.loads(line)
        out[s["doc_id"]] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--lm-eval-dir", default="", help="lm_eval --output_path used with --log_samples")
    ap.add_argument("--verify", action="store_true", help="also run the library mc_accuracy and compare")
    ap.add_argument("--out", default="outputs/nanolm/hw3/crosscheck")
    ap.add_argument("--items-jsonl", default="", help="(testing) items instead of ARC-Easy from the Hub")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from nanolm.benchmarks import arc_items, mc_accuracy

    dev = "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(dev)
    if args.items_jsonl:
        items = [json.loads(l) for l in Path(args.items_jsonl).read_text().splitlines()]
    else:
        items = arc_items()
    items = items[: args.limit] if args.limit else items
    n = len(items)

    rows = mc_scores(model, tok, items, dev)
    preds = {k: decide(rows, k) for k in ("raw", "chars", "tokens", "bytes")}
    acc = {k: sum(p == r["label"] for p, r in zip(v, rows)) / n for k, v in preds.items()}
    se = {k: math.sqrt(a * (1 - a) / n) for k, a in acc.items()}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"# Scoring-rule check: {args.model}, ARC-Easy test, first {n} questions ({args.dtype}, {dev})", "",
             "| rule | accuracy | SE |", "|---|---:|---:|"]
    names = {"raw": "acc (sum log p)", "chars": "acc_norm (/chars, lm_eval)", "tokens": "acc_norm (/tokens)",
             "bytes": "acc_norm (/bytes incl. space)"}
    for k in preds:
        lines.append(f"| {names[k]} | {acc[k]:.4f} | {se[k]:.4f} |")

    if args.verify:
        lib = mc_accuracy(model, tok, items, dev)
        ok = abs(lib["acc"] - acc["raw"]) < 1e-12 and abs(lib["acc_norm"] - acc["chars"]) < 1e-12
        lines += ["", f"library mc_accuracy: acc {lib['acc']:.4f}, acc_norm {lib['acc_norm']:.4f} -> "
                      f"{'identical to this script' if ok else 'MISMATCH'}"]

    # ---- flips: chars -> tokens
    flips = [i for i in range(n) if preds["chars"][i] != preds["tokens"][i]]
    c2t_gain = sum(preds["tokens"][i] == rows[i]["label"] for i in flips)
    c2t_loss = sum(preds["chars"][i] == rows[i]["label"] for i in flips)
    # direction of the length bias: chars-per-token of the choice each rule picked
    def cpt(i, j):
        c = rows[i]["choices"][j]
        return c["chars"] / c["tokens"]
    tok_pick_cpt = [cpt(i, preds["tokens"][i]) for i in flips]
    chr_pick_cpt = [cpt(i, preds["chars"][i]) for i in flips]
    tok_pick_len = [rows[i]["choices"][preds["tokens"][i]]["tokens"] for i in flips]
    chr_pick_len = [rows[i]["choices"][preds["chars"][i]]["tokens"] for i in flips]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    # paired significance of the accuracy change (exact McNemar / sign test on the flips)
    b, c = c2t_gain, c2t_loss
    from math import comb
    k = min(b, c)
    p_mcnemar = min(1.0, 2 * sum(comb(b + c, i) for i in range(k + 1)) / 2 ** (b + c)) if b + c else 1.0
    lines += ["", "## chars -> tokens normalization",
              f"- answers that flip: **{len(flips)} / {n}** ({100 * len(flips) / n:.1f}%)",
              f"- of these, now correct: {b}; were correct before: {c}; net {b - c:+d} "
              f"({100 * (b - c) / n:+.2f} points), exact McNemar p = {p_mcnemar:.3f}",
              f"- tokens in the choice picked: /tokens {mean(tok_pick_len):.2f} vs /chars {mean(chr_pick_len):.2f}",
              f"- chars per token of the choice picked: /tokens {mean(tok_pick_cpt):.2f} vs /chars {mean(chr_pick_cpt):.2f}",
              f"- other flips for reference: raw->chars {sum(preds['raw'][i] != preds['chars'][i] for i in range(n))}, "
              f"chars->bytes(+space) {sum(preds['chars'][i] != preds['bytes'][i] for i in range(n))}"]

    # ---- per-question agreement with lm_eval
    le = load_lm_eval_samples(args.lm_eval_dir) if args.lm_eval_dir else None
    if le:
        agree_acc = agree_norm = maxdiff = 0
        ncmp = 0
        for i, r in enumerate(rows):
            s = le.get(i)
            if s is None:
                continue
            ncmp += 1
            if "filtered_resps" in s:                       # [[ll, is_greedy], ...] one per choice
                ll = [float(x[0]) for x in s["filtered_resps"]]
            else:                                           # resps: [[[ll, is_greedy]], ...]
                ll = [float(x[0][0] if isinstance(x[0], (list, tuple)) else x[0]) for x in s["resps"]]
            maxdiff = max(maxdiff, max(abs(a - c["ll"]) for a, c in zip(ll, r["choices"])))
            agree_acc += int(argmax(ll) == preds["raw"][i])
            lens = [c["chars"] for c in r["choices"]]
            agree_norm += int(argmax([a / L for a, L in zip(ll, lens)]) == preds["chars"][i])
        le_acc = sum(s.get("acc", 0) for s in le.values()) / len(le)
        le_norm = sum(s.get("acc_norm", 0) for s in le.values()) / len(le)
        lines += ["", "## agreement with lm_eval (per question)",
                  f"- lm_eval: acc {le_acc:.4f}, acc_norm {le_norm:.4f} (n={len(le)})",
                  f"- same arg-max (acc): {agree_acc}/{ncmp}; same arg-max (acc_norm): {agree_norm}/{ncmp}",
                  f"- max |log-likelihood difference| over all choices: {maxdiff:.2e} nats"]

    # examples of flips for the report
    lines += ["", "## first flipped questions (chars-pick vs tokens-pick)"]
    for i in flips[:8]:
        it, r = items[i], rows[i]
        def desc(j):
            c = r["choices"][j]
            return (f"{it['choices'][j].strip()!r} (ll {c['ll']:.2f}, {c['chars']} ch, {c['tokens']} tok; "
                    f"/ch {c['ll'] / c['chars']:.3f}, /tok {c['ll'] / c['tokens']:.3f})")
        q = it["context"].replace("\n", " ")[:110]
        lines += [f"- Q{i}: {q}", f"  - gold: {desc(r['label'])}",
                  f"  - /chars picks: {desc(preds['chars'][i])}", f"  - /tokens picks: {desc(preds['tokens'][i])}"]
    text = "\n".join(lines) + "\n"
    (out / "norm_flip.md").write_text(text)
    (out / "norm_flip.json").write_text(json.dumps({"model": args.model, "n": n, "acc": acc, "se": se,
                                                    "flips_chars_to_tokens": flips, "rows": rows}, indent=1))
    print(text)


if __name__ == "__main__":
    main()
