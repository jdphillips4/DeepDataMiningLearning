"""HW3 task 2 without re-running the model: char -> token normalization flips, computed from the
per-choice log-likelihoods that lm_eval logged (--log_samples). Only the tokenizer is loaded.

    HF_HUB_OFFLINE=1 python HW3_Submission/scripts/flip_from_lmeval.py HuggingFaceTB/SmolLM2-360M \
        outputs/nanolm/hw3/crosscheck/lm_eval

For each question: acc = argmax sum log p; acc_norm = argmax (sum log p)/len(choice chars) -- both are
recomputed here and checked against lm_eval's own per-question acc / acc_norm fields; then the token
rule divides by the number of tokens the choice adds after the context (what mc_accuracy scores).
"""
from __future__ import annotations

import json
import math
import sys
from math import comb
from pathlib import Path


def main():
    model, d = sys.argv[1], sys.argv[2]
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("outputs/nanolm/hw3/crosscheck")
    files = sorted(Path(d).rglob("samples_arc_easy*.jsonl"))
    if not files:
        raise SystemExit(f"no samples_arc_easy*.jsonl under {d} (lm_eval needs --log_samples)")
    rows = [json.loads(l) for l in files[-1].read_text().splitlines() if l.strip()]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)

    def ll_of(s):
        if "filtered_resps" in s:
            return [float(x[0]) for x in s["filtered_resps"]]
        return [float(x[0][0] if isinstance(x[0], (list, tuple)) else x[0]) for x in s["resps"]]

    am = lambda xs: max(range(len(xs)), key=xs.__getitem__)
    n = len(rows)
    P = {"raw": [], "chars": [], "tokens": [], "bytes": []}
    agree_acc = agree_norm = 0
    gold, info = [], []
    for s in rows:
        ll = ll_of(s)
        A = s.get("arguments", [])
        if isinstance(A, dict):                      # lm_eval >= 0.4.5: {"gen_args_0": {"arg_0": ctx, "arg_1": cont}}
            A = [[v["arg_0"], v["arg_1"]] for _, v in sorted(A.items(), key=lambda kv: int(kv[0].split("_")[-1]))]
        ctx, conts = A[0][0], [a[1] for a in A]
        n_ctx = len(tok(ctx, add_special_tokens=False)["input_ids"])
        toks = [len(tok(ctx + c, add_special_tokens=False)["input_ids"]) - n_ctx for c in conts]
        chars = [len(c.lstrip(" ")) for c in conts]
        bts = [len(c.encode("utf-8")) for c in conts]
        g = int(s["target"]) if str(s.get("target", "")).isdigit() else s["doc"]["choices"]["label"].index(s["doc"]["answerKey"])
        p = {"raw": am(ll), "chars": am([a / b for a, b in zip(ll, chars)]),
             "tokens": am([a / b for a, b in zip(ll, toks)]), "bytes": am([a / b for a, b in zip(ll, bts)])}
        for k in P:
            P[k].append(p[k])
        gold.append(g)
        agree_acc += int((p["raw"] == g) == bool(s.get("acc", p["raw"] == g)))
        agree_norm += int((p["chars"] == g) == bool(s.get("acc_norm", p["chars"] == g)))
        info.append({"q": s["doc"].get("question", ""), "choices": [c.strip() for c in conts], "ll": ll,
                     "chars": chars, "tokens": toks, "gold": g})
    acc = {k: sum(a == b for a, b in zip(v, gold)) / n for k, v in P.items()}
    flips = [i for i in range(n) if P["chars"][i] != P["tokens"][i]]
    b = sum(P["tokens"][i] == gold[i] for i in flips)
    c = sum(P["chars"][i] == gold[i] for i in flips)
    k = min(b, c)
    p_mc = min(1.0, 2 * sum(comb(b + c, i) for i in range(k + 1)) / 2 ** (b + c)) if b + c else 1.0
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    cpt = lambda i, j: info[i]["chars"][j] / info[i]["tokens"][j]
    L = [f"# Char vs token normalization from lm_eval's logged log-likelihoods ({model}, ARC-Easy, n={n})", "",
         "| rule | accuracy | SE |", "|---|---:|---:|"]
    for kk, name in (("raw", "acc (sum log p)"), ("chars", "acc_norm (/chars) = lm_eval"),
                     ("tokens", "acc_norm (/tokens)"), ("bytes", "acc_norm (/bytes incl. space)")):
        L.append(f"| {name} | {acc[kk]:.4f} | {math.sqrt(acc[kk] * (1 - acc[kk]) / n):.4f} |")
    L += ["", f"- recomputed rules match lm_eval's per-question acc: {agree_acc}/{n}, acc_norm: {agree_norm}/{n}",
          f"- chars -> tokens: **{len(flips)} / {n}** answers flip ({100 * len(flips) / n:.1f}%); "
          f"now correct {b}, were correct {c}, net {b - c:+d} ({100 * (b - c) / n:+.2f} points), exact McNemar p = {p_mc:.3f}",
          f"- tokens in the choice picked: /tokens {mean([info[i]['tokens'][P['tokens'][i]] for i in flips]):.2f} "
          f"vs /chars {mean([info[i]['tokens'][P['chars'][i]] for i in flips]):.2f}",
          f"- chars per token of the choice picked: /tokens {mean([cpt(i, P['tokens'][i]) for i in flips]):.2f} "
          f"vs /chars {mean([cpt(i, P['chars'][i]) for i in flips]):.2f}",
          f"- raw -> chars flips: {sum(P['raw'][i] != P['chars'][i] for i in range(n))}; "
          f"chars -> bytes(+space) flips: {sum(P['chars'][i] != P['bytes'][i] for i in range(n))}", "",
          "## first flipped questions"]
    for i in flips[:8]:
        it = info[i]
        d_ = lambda j: (f"{it['choices'][j]!r} (ll {it['ll'][j]:.2f}, {it['chars'][j]} ch, {it['tokens'][j]} tok; "
                        f"/ch {it['ll'][j] / it['chars'][j]:.3f}, /tok {it['ll'][j] / it['tokens'][j]:.3f})")
        L += [f"- {it['q'][:100]}", f"  - gold: {d_(it['gold'])}", f"  - /chars: {d_(P['chars'][i])}",
              f"  - /tokens: {d_(P['tokens'][i])}"]
    text = "\n".join(L) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    (out / "norm_flip.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
