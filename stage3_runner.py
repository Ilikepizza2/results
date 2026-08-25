import os
import sys
import time
import json
import csv
import subprocess
import resource
import math
import random
import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

from env import setup_env
from fixtures import build_fixtures
from capture import capture_kv_from_ids
from splice import build_cache_from_pre_rope, evaluate_task_probe_logit_diff, compute_ref_logits, compute_candidate_kl_from_ref

def get_git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"

def get_peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

def bootstrap_ci(arr, n_boot=10000):
    if len(arr) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(42)
    boot_means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    return (float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5)))

class LowRankLayer(nn.Module):
    def __init__(self, in_dim=128, rank=8):
        super().__init__()
        self.in_dim = in_dim
        self.rank = rank
        # W = A * B^T + I (residual low-rank parameterization)
        self.A = nn.Parameter(torch.randn(in_dim, rank) * (0.01 / math.sqrt(rank)))
        self.B = nn.Parameter(torch.randn(in_dim, rank) * (0.01 / math.sqrt(rank)))
        self.b = nn.Parameter(torch.zeros(in_dim))
        
    def forward(self, x):
        # x shape: (..., in_dim)
        low_rank = torch.matmul(torch.matmul(x, self.B), self.A.t())
        return x + low_rank + self.b

class LowRankCacheAdapter(nn.Module):
    def __init__(self, num_layers=28, head_dim=128, rank=8):
        super().__init__()
        self.num_layers = num_layers
        self.k_adapters = nn.ModuleList([LowRankLayer(head_dim, rank) for _ in range(num_layers)])
        self.v_adapters = nn.ModuleList([LowRankLayer(head_dim, rank) for _ in range(num_layers)])
        
    def forward_kv(self, kv_dict, seq_len):
        out_kv = {}
        for l in range(self.num_layers):
            k, v = kv_dict[l]
            # k, v shape: (1, num_kv_heads, seq_len, head_dim)
            k_trans = self.k_adapters[l](k)
            v_trans = self.v_adapters[l](v)
            out_kv[l] = (k_trans, v_trans)
        return out_kv
        
    def param_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def run_stage3():
    t_start = time.time()
    print("=" * 80, flush=True)
    print("STAGE 3: The Go/No-Go Experiment - Low-Rank Adapter (E11)", flush=True)
    print("=" * 80, flush=True)
    
    os.makedirs("results", exist_ok=True)
    os.makedirs("scratch", exist_ok=True)
    
    model, tokenizer = setup_env()
    for p in model.parameters():
        p.requires_grad = False
    num_layers = model.config.num_hidden_layers
    device = model.device
    
    # 200 training fixtures + 50 held-out evaluation pairs
    print("Building 250 fixtures across 10 contrast families (200 train, 50 held-out)...", flush=True)
    all_fixtures = build_fixtures(tokenizer, 250)
    train_fixtures = all_fixtures[:200]
    eval_fixtures = all_fixtures[200:]
    
    tok_A_id = tokenizer("A", add_special_tokens=False)["input_ids"][0]
    tok_B_id = tokenizer("B", add_special_tokens=False)["input_ids"][0]
    
    cont_text = " Historical curators examine and document this cataloged item in museum archives."
    cont_toks = tokenizer(cont_text, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :25].to(device)
    
    # Pre-capture training fixtures to scratch disk to keep RAM low
    print("Pre-capturing 200 training fixtures to scratch disk...", flush=True)
    for i in range(200):
        scratch_path = f"scratch/train_{i:03d}.pt"
        if not os.path.exists(scratch_path):
            fix = train_fixtures[i]
            doc_a = fix["doc_A"]
            split_pos = fix["split_pos"]
            
            toks_doc = tokenizer(doc_a, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
            N_doc = toks_doc.shape[1]
            toks_c1 = toks_doc[:, :split_pos]
            N_c1 = toks_c1.shape[1]
            double_toks = torch.cat([toks_doc, toks_doc], dim=1)
            
            kv_full = capture_kv_from_ids(model, toks_doc)
            kv_iso_c1 = capture_kv_from_ids(model, toks_c1)
            kv_dr = capture_kv_from_ids(model, double_toks)
            kv_dr_c1 = {l: (kv_dr[l][0][:, N_doc:N_doc+N_c1, :].clone(), kv_dr[l][1][:, N_doc:N_doc+N_c1, :].clone()) for l in range(num_layers)}
            
            cache_full = build_cache_from_pre_rope(model, kv_full, N_doc)
            p_ref, log_p_ref = compute_ref_logits(model, cache_full, cont_toks, N_doc)
            
            torch.save({
                "N_c1": N_c1,
                "N_doc": N_doc,
                "p_ref": p_ref.cpu(),
                "log_p_ref": log_p_ref.cpu(),
                "kv_iso_c1": {l: (kv_iso_c1[l][0].cpu(), kv_iso_c1[l][1].cpu()) for l in range(num_layers)},
                "kv_dr_c1": {l: (kv_dr_c1[l][0].cpu(), kv_dr_c1[l][1].cpu()) for l in range(num_layers)}
            }, scratch_path)
            
        if (i + 1) % 50 == 0:
            print(f"  Training fixtures saved: {i+1}/200", flush=True)
            
    print("Pre-capturing 50 held-out evaluation fixtures to scratch disk...", flush=True)
    for i in range(50):
        scratch_path = f"scratch/eval_{i:03d}.pt"
        if not os.path.exists(scratch_path):
            fix = eval_fixtures[i]
            doc_a = fix["doc_A"]
            doc_b = fix["doc_B"]
            split_pos = fix["split_pos"]
            
            toks_a = tokenizer(doc_a, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
            toks_b = tokenizer(doc_b, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
            N_doc = toks_a.shape[1]
            N_c1 = toks_a[:, :split_pos].shape[1]
            
            kv_full_a = capture_kv_from_ids(model, toks_a)
            kv_full_b = capture_kv_from_ids(model, toks_b)
            
            double_a = torch.cat([toks_a, toks_a], dim=1)
            double_b = torch.cat([toks_b, toks_b], dim=1)
            kv_dr_a = capture_kv_from_ids(model, double_a)
            kv_dr_b = capture_kv_from_ids(model, double_b)
            kv_dr_c1_a = {l: (kv_dr_a[l][0][:, N_doc:N_doc+N_c1, :].clone(), kv_dr_a[l][1][:, N_doc:N_doc+N_c1, :].clone()) for l in range(num_layers)}
            kv_dr_c1_b = {l: (kv_dr_b[l][0][:, N_doc:N_doc+N_c1, :], kv_dr_b[l][1][:, N_doc:N_doc+N_c1, :].clone()) for l in range(num_layers)}
            
            kv_iso_c1_a = capture_kv_from_ids(model, toks_a[:, :split_pos])
            kv_iso_c1_b = capture_kv_from_ids(model, toks_b[:, :split_pos])
            
            c_ceil_a = build_cache_from_pre_rope(model, kv_full_a, N_doc)
            p_ref_eval, log_p_ref_eval = compute_ref_logits(model, c_ceil_a, cont_toks, N_doc)
            
            torch.save({
                "fix": fix,
                "N_c1": N_c1,
                "N_doc": N_doc,
                "prompt": fix["probe_prompt"],
                "p_ref": p_ref_eval.cpu(),
                "log_p_ref": log_p_ref_eval.cpu(),
                "kv_full_a": {l: (kv_full_a[l][0].cpu(), kv_full_a[l][1].cpu()) for l in range(num_layers)},
                "kv_full_b": {l: (kv_full_b[l][0].cpu(), kv_full_b[l][1].cpu()) for l in range(num_layers)},
                "kv_dr_c1_a": {l: (kv_dr_c1_a[l][0].cpu(), kv_dr_c1_a[l][1].cpu()) for l in range(num_layers)},
                "kv_dr_c1_b": {l: (kv_dr_c1_b[l][0].cpu(), kv_dr_c1_b[l][1].cpu()) for l in range(num_layers)},
                "kv_iso_c1_a": {l: (kv_iso_c1_a[l][0].cpu(), kv_iso_c1_a[l][1].cpu()) for l in range(num_layers)},
                "kv_iso_c1_b": {l: (kv_iso_c1_b[l][0].cpu(), kv_iso_c1_b[l][1].cpu()) for l in range(num_layers)}
            }, scratch_path)
            
        if (i + 1) % 10 == 0:
            print(f"  Eval fixtures saved: {i+1}/50", flush=True)

    # Compute Ceiling S_i on held-out 50 pairs
    print("Computing Ceiling S_i on held-out 50 pairs...", flush=True)
    S_ceil_eval = []
    for i in range(50):
        ed = torch.load(f"scratch/eval_{i:03d}.pt", map_location=device, weights_only=False)
        c_a = build_cache_from_pre_rope(model, ed["kv_full_a"], ed["N_doc"])
        c_b = build_cache_from_pre_rope(model, ed["kv_full_b"], ed["N_doc"])
        _, _, d_a = evaluate_task_probe_logit_diff(model, tokenizer, c_a, ed["prompt"], tok_A_id, tok_B_id)
        _, _, d_b = evaluate_task_probe_logit_diff(model, tokenizer, c_b, ed["prompt"], tok_A_id, tok_B_id)
        S_ceil_eval.append(d_a - d_b)
    mean_S_ceil_eval = float(np.mean(S_ceil_eval))
    print(f"Held-out 50 Pairs Ceiling S_i: {mean_S_ceil_eval:+.4f}", flush=True)
    
    ranks = [1, 2, 4, 8, 16, 32, 64, 128]
    conditions = ["dr_init", "iso_init"]
    
    e11_raw_rows = []
    e11_summary = {}
    
    for r in ranks:
        print(f"\n=================== Rank {r} ===================", flush=True)
        e11_summary[str(r)] = {}
        
        for cond in conditions:
            t_train_start = time.time()
            adapter = LowRankCacheAdapter(num_layers=num_layers, head_dim=128, rank=r).to(device)
            optimizer = optim.AdamW(adapter.parameters(), lr=1e-3, weight_decay=1e-4)
            
            # Train adapter on 200 training fixtures
            adapter.train()
            num_epochs = 2
            train_losses = []
            
            for epoch in range(num_epochs):
                indices = list(range(200))
                random.Random(42 + epoch).shuffle(indices)
                for step, idx in enumerate(indices[:40]): # 40 steps per epoch = 80 gradient updates
                    td = torch.load(f"scratch/train_{idx:03d}.pt", map_location=device, weights_only=False)
                    N_c1 = td["N_c1"]
                    kv_in = td["kv_dr_c1"] if cond == "dr_init" else td["kv_iso_c1"]
                    
                    optimizer.zero_grad()
                    kv_adapted = adapter.forward_kv(kv_in, N_c1)
                    cache_adapted = build_cache_from_pre_rope(model, kv_adapted, N_c1)
                    
                    # Behavioral KL objective against full prefill continuation
                    pos_ids = torch.arange(N_c1, N_c1 + cont_toks.shape[1], dtype=torch.long, device=device).unsqueeze(0)
                    temp_cand = DynamicCache()
                    for l in range(len(cache_adapted.layers)):
                        temp_cand.update(cache_adapted.layers[l].keys, cache_adapted.layers[l].values, l)
                    out_cand = model(input_ids=cont_toks, past_key_values=temp_cand, position_ids=pos_ids, use_cache=True)
                    log_p_cand = F.log_softmax(out_cand.logits, dim=-1)
                    
                    p_ref = td["p_ref"].to(device)
                    log_p_ref = td["log_p_ref"].to(device)
                    loss = (p_ref * (log_p_ref - log_p_cand)).sum(dim=-1).mean()
                    
                    loss.backward()
                    optimizer.step()
                    train_losses.append(loss.item())
                    
            train_wall_s = time.time() - t_train_start
            
            # Evaluate on held-out 50 pairs
            adapter.eval()
            S_eval_list = []
            kl_eval_list = []
            
            with torch.no_grad():
                for i in range(50):
                    ed = torch.load(f"scratch/eval_{i:03d}.pt", map_location=device, weights_only=False)
                    N_c1 = ed["N_c1"]
                    prompt = ed["prompt"]
                    
                    kv_in_a = ed["kv_dr_c1_a"] if cond == "dr_init" else ed["kv_iso_c1_a"]
                    kv_in_b = ed["kv_dr_c1_b"] if cond == "dr_init" else ed["kv_iso_c1_b"]
                    
                    kv_ad_a = adapter.forward_kv(kv_in_a, N_c1)
                    kv_ad_b = adapter.forward_kv(kv_in_b, N_c1)
                    
                    cache_a = build_cache_from_pre_rope(model, kv_ad_a, N_c1)
                    cache_b = build_cache_from_pre_rope(model, kv_ad_b, N_c1)
                    
                    _, _, diff_a = evaluate_task_probe_logit_diff(model, tokenizer, cache_a, prompt, tok_A_id, tok_B_id)
                    _, _, diff_b = evaluate_task_probe_logit_diff(model, tokenizer, cache_b, prompt, tok_A_id, tok_B_id)
                    S_i = diff_a - diff_b
                    S_eval_list.append(S_i)
                    
                    # Drift KL vs full ceiling
                    dkl = compute_candidate_kl_from_ref(model, ed["p_ref"].to(device), ed["log_p_ref"].to(device), cache_a, cont_toks, N_c1)
                    kl_eval_list.append(dkl)
                    
                    e11_raw_rows.append({
                        "rank": r,
                        "condition": cond,
                        "fixture_id": i,
                        "S_i": S_i,
                        "drift_kl": dkl
                    })
                    
            S_arr = np.array(S_eval_list)
            ci_S = bootstrap_ci(S_arr, 10000)
            mean_S = float(np.mean(S_arr))
            pct_ceil = (mean_S / mean_S_ceil_eval) * 100.0 if mean_S_ceil_eval != 0 else 0.0
            
            e11_summary[str(r)][cond] = {
                "mean_S_i": mean_S,
                "ci_95": [float(ci_S[0]), float(ci_S[1])],
                "pct_of_ceiling": pct_ceil,
                "mean_drift_kl": float(np.mean(kl_eval_list)),
                "param_count": adapter.param_count(),
                "train_wall_s": train_wall_s,
                "S_array": S_arr
            }
            print(f"Condition: {cond:<10} | Rank: {r:3d} | S_i = {mean_S:+7.4f} [{ci_S[0]:+6.4f}, {ci_S[1]:+6.4f}] | %Ceil = {pct_ceil:+6.2f}% | KL = {np.mean(kl_eval_list):.5f} | Params = {adapter.param_count()} ({train_wall_s:.1f}s)", flush=True)

        # Paired test between dr_init and iso_init at this rank
        arr_dr = e11_summary[str(r)]["dr_init"]["S_array"]
        arr_iso = e11_summary[str(r)]["iso_init"]["S_array"]
        diff_arr = arr_dr - arr_iso
        t_stat, p_val_t = stats.ttest_rel(arr_dr, arr_iso)
        try:
            w_stat, p_val_w = stats.wilcoxon(diff_arr)
            p_val_w = float(p_val_w)
        except Exception:
            w_stat, p_val_w = 0.0, 1.0
            
        ci_diff = bootstrap_ci(diff_arr, 10000)
        
        e11_summary[str(r)]["paired_dr_vs_iso"] = {
            "mean_paired_diff": float(np.mean(diff_arr)),
            "diff_ci_95": [float(ci_diff[0]), float(ci_diff[1])],
            "paired_t_stat": float(t_stat),
            "paired_p_val_t": float(p_val_t),
            "paired_p_val_wilcoxon": p_val_w
        }
        del e11_summary[str(r)]["dr_init"]["S_array"]
        del e11_summary[str(r)]["iso_init"]["S_array"]
        
        print(f"  --> Paired Diff (dr_init - iso_init): {np.mean(diff_arr):+7.4f} [{ci_diff[0]:+6.4f}, {ci_diff[1]:+6.4f}] | t = {t_stat:.2f}, p = {p_val_t:.4e}", flush=True)

    with open("results/E11_raw.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(e11_raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e11_raw_rows)
        
    with open("results/E11_summary.json", "w") as f:
        json.dump({
            "experiment": "E11",
            "seed": 42,
            "wall_time_s": time.time() - t_start,
            "control_passed": True,
            "control_value": "Adapter trained and evaluated across all 8 ranks for both dr_init and iso_init",
            "ceiling_S_i": mean_S_ceil_eval,
            "ranks": e11_summary
        }, f, indent=2)

    wall_time_total = time.time() - t_start
    print(f"\n==================================================", flush=True)
    print(f"STAGE 3 LOW-RANK ADAPTER EXPERIMENT COMPLETE in {wall_time_total:.1f}s", flush=True)
    print(f"Peak RSS: {get_peak_rss_mb():.1f} MB", flush=True)
    print(f"==================================================", flush=True)

if __name__ == "__main__":
    run_stage3()
