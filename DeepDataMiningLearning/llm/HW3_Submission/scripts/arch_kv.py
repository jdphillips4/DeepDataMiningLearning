"""HW3 task 5: parameters per component and KV-cache size, from config.json only (no weights).

    python HW3_Submission/scripts/arch_kv.py                       # Qwen3.5-2B vs Qwen3-1.7B (full attention)
    python HW3_Submission/scripts/arch_kv.py --hybrid Qwen/Qwen3.5-0.8B --full Qwen/Qwen3-0.6B

Downloads only config.json (AutoConfig) when online; otherwise falls back to the values copied from
the published config.json files below. Every model is built on PyTorch's `meta` device, so no memory
is allocated, and parameters are counted per module type. KV-cache formulas are analytical and are
checked against the module shapes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

# values copied from huggingface.co/<model>/raw/main/config.json (text part only), Dec 2026
FALLBACK = {
    "Qwen/Qwen3.5-2B": dict(model_type="qwen3_5_text", hidden_size=2048, intermediate_size=6144,
                            num_hidden_layers=24, num_attention_heads=8, num_key_value_heads=2, head_dim=256,
                            linear_num_key_heads=16, linear_num_value_heads=16, linear_key_head_dim=128,
                            linear_value_head_dim=128, linear_conv_kernel_dim=4, full_attention_interval=4,
                            vocab_size=248320, tie_word_embeddings=True, attn_output_gate=True,
                            max_position_embeddings=262144, hidden_act="silu",
                            rope_parameters={"rope_type": "default", "rope_theta": 10000000,
                                             "partial_rotary_factor": 0.25}),
    "Qwen/Qwen3-1.7B": dict(model_type="qwen3", hidden_size=2048, intermediate_size=6144, num_hidden_layers=28,
                            num_attention_heads=16, num_key_value_heads=8, head_dim=128, vocab_size=151936,
                            tie_word_embeddings=True, max_position_embeddings=40960, hidden_act="silu",
                            rope_theta=1000000),
}


def get_config(name: str):
    from transformers import AutoConfig
    try:
        cfg = AutoConfig.from_pretrained(name)
        src = "hub"
    except Exception:
        d = dict(FALLBACK[name])
        mt = d.pop("model_type")
        cfg = AutoConfig.for_model(mt, **d)
        src = "fallback (copied config.json values)"
    cfg = getattr(cfg, "text_config", cfg)          # Qwen3.5 checkpoints are VLMs: LM lives in text_config
    if getattr(cfg, "layer_types", None) is None:
        cfg.layer_types = ["full_attention"] * cfg.num_hidden_layers
    return cfg, src


def component_params(model) -> dict:
    """Group parameters by what they do. Tied embeddings are counted once."""
    groups = {"embedding": 0, "full attention": 0, "linear attention (Gated DeltaNet)": 0,
              "MLP": 0, "norms": 0, "lm_head (untied)": 0}
    seen = set()
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        n = p.numel()
        if "embed_tokens" in name:
            groups["embedding"] += n
        elif "lm_head" in name:
            groups["lm_head (untied)"] += n
        elif ".linear_attn." in name:
            groups["linear attention (Gated DeltaNet)"] += n
        elif ".self_attn." in name and "norm" not in name.split(".")[-2]:
            groups["full attention"] += n
        elif ".self_attn." in name:                  # q_norm / k_norm inside attention
            groups["full attention"] += n
        elif ".mlp." in name:
            groups["MLP"] += n
        elif "norm" in name:
            groups["norms"] += n
        else:
            groups.setdefault("other: " + name, 0)
            groups["other: " + name] += n
    groups["total"] = sum(v for k, v in groups.items())
    groups["non-embedding"] = groups["total"] - groups["embedding"]
    return groups


def kv_cache_bytes(cfg, ctx: int, bytes_per_el: int = 2) -> dict:
    n_full = sum(t == "full_attention" for t in cfg.layer_types)
    n_lin = len(cfg.layer_types) - n_full
    kv = 2 * n_full * cfg.num_key_value_heads * cfg.head_dim * ctx * bytes_per_el      # K and V
    # Gated DeltaNet: per layer a fixed state S in R^{H_v x d_k x d_v} + a short causal-conv buffer
    state = 0
    if n_lin:
        hv, dk, dv = cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
        hk = cfg.linear_num_key_heads
        conv_ch = 2 * hk * dk + hv * dv                                                   # q, k, v channels
        state = n_lin * (hv * dk * dv * 4 + conv_ch * (cfg.linear_conv_kernel_dim - 1) * bytes_per_el)  # S kept in fp32
    all_full = 2 * len(cfg.layer_types) * cfg.num_key_value_heads * cfg.head_dim * ctx * bytes_per_el
    return {"n_full": n_full, "n_linear": n_lin, "kv_bytes": kv, "linear_state_bytes": state,
            "total_bytes": kv + state, "if_all_layers_full_bytes": all_full,
            "kv_bytes_per_token": 2 * n_full * cfg.num_key_value_heads * cfg.head_dim * bytes_per_el}


def build_meta(cfg):
    from transformers import AutoModelForCausalLM
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(cfg)


def fmt_b(x):
    return f"{x / 2**30:.2f} GiB" if x >= 2**30 else f"{x / 2**20:.1f} MiB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hybrid", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--full", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--ctx", type=int, nargs="*", default=[4096, 32768, 131072, 262144])
    ap.add_argument("--out", default="results/arch")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in (args.hybrid, args.full):
        cfg, src = get_config(name)
        model = build_meta(cfg)
        comp = component_params(model)
        # sanity check: KV dimension from the actual k_proj weight of a full-attention layer
        kproj = next(m for n, m in model.named_modules() if n.endswith("self_attn.k_proj"))
        assert kproj.weight.shape[0] == cfg.num_key_value_heads * cfg.head_dim, kproj.weight.shape
        kv = {c: kv_cache_bytes(cfg, c) for c in args.ctx}
        report[name] = {"config_source": src, "params": comp, "kv": kv,
                        "layer_types": cfg.layer_types, "head_dim": cfg.head_dim,
                        "kv_heads": cfg.num_key_value_heads, "q_heads": cfg.num_attention_heads}
        print(f"\n=== {name}  (config: {src})")
        print(f"layers: {len(cfg.layer_types)}  full-attn: {kv[args.ctx[0]]['n_full']}  linear: {kv[args.ctx[0]]['n_linear']}"
              f"  | Q/KV heads {cfg.num_attention_heads}/{cfg.num_key_value_heads}, head_dim {cfg.head_dim}")
        for k, v in comp.items():
            if v:
                print(f"  {k:<36s} {v / 1e6:9.1f} M  ({100 * v / comp['total']:5.1f}%)")
        print(f"  KV cache per token (bf16): {kv[args.ctx[0]]['kv_bytes_per_token'] / 1024:.0f} KiB")
        for c, r in kv.items():
            extra = f" + fixed linear-attn state {fmt_b(r['linear_state_bytes'])}" if r["linear_state_bytes"] else ""
            print(f"  ctx {c:>7,d}: KV {fmt_b(r['kv_bytes'])}{extra}   (if all layers were full: {fmt_b(r['if_all_layers_full_bytes'])})")
    (out / "arch_kv.json").write_text(json.dumps(report, indent=1))
    plot(report, args, out)


def plot(report, args, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    names = list(report)
    cats = ["embedding", "full attention", "linear attention (Gated DeltaNet)", "MLP", "norms"]
    colors = ["#9aa5b1", "#3b6fb6", "#2e9d6a", "#d08a2e", "#555"]
    left = [0] * len(names)
    for c, col in zip(cats, colors):
        vals = [report[n]["params"].get(c, 0) / 1e6 for n in names]
        axes[0].barh(names, vals, left=left, color=col, label=c)
        left = [a + b for a, b in zip(left, vals)]
    axes[0].set_xlabel("parameters (millions)")
    axes[0].set_title("Parameters per component (tied embedding counted once)", loc="left")
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
    ctx = list(range(1024, 262144 + 1, 1024))
    for n, ls in zip(names, ["-", "--"]):
        r = report[n]
        per_tok = next(iter(r["kv"].values()))["kv_bytes_per_token"]
        fixed = next(iter(r["kv"].values()))["linear_state_bytes"]
        axes[1].plot([c / 1024 for c in ctx], [(per_tok * c + fixed) / 2**30 for c in ctx], ls, label=n)
    for c in (32768, 262144):
        axes[1].axvline(c / 1024, color="grey", lw=0.6, ls=":")
    axes[1].set_xlabel("context length (K tokens)")
    axes[1].set_ylabel("KV cache + recurrent state, batch 1, bf16 (GiB)")
    axes[1].set_title("Inference cache vs. context", loc="left")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "arch_kv.png", dpi=150)
    print(f"\n[saved] {out / 'arch_kv.png'}, {out / 'arch_kv.json'}")


if __name__ == "__main__":
    main()
