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
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

from env import setup_env
from fixtures import build_fixtures
from capture import capture_kv_from_ids
from splice import build_cache_from_pre_rope, compute_ref_logits, compute_candidate_kl_from_ref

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

def run_e16():
    t_start = time.time()
    print("=" * 80, flush=True)
    print("ROUND 3 - STEP 5: E16 Mass-Gated Exact Selection", flush=True)
    print("=" * 80, flush=True)
    
    os.makedirs("results", exist_ok=True)
    
    model, tokenizer = setup_env()
    for p in model.parameters():
        p.requires_grad = False
    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads
    device = model.device
    
    print("Building 50 fixtures across 10 contrast families...", flush=True)
    fixtures = build_fixtures(tokenizer, 50)
    
    cont_text = " Historical curators examine and document this cataloged item in museum archives."
    cont_toks = tokenizer(cont_text, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :25].to(device)
    
    def build_repaired_cache(d, patched_indices):
        N_doc = d["N_doc"]
        N_c1 = d["N_c1"]
        kv_repaired = {}
        for l in range(num_layers):
            k1, v1 = d["kv_c1"][l]
            k2, v2 = d["kv_c2_iso"][l]
            k2_rep, v2_rep = k2.clone(), v2.clone()
            k_fp = d["kv_full"][l][0][:, N_c1:N_doc, :]
            v_fp = d["kv_full"][l][1][:, N_c1:N_doc, :]
            for idx in patched_indices:
                k2_rep[:, idx, :] = k_fp[:, idx, :]
                v2_rep[:, idx, :] = v_fp[:, idx, :]
            kv_repaired[l] = (torch.cat([k1, k2_rep], dim=1), torch.cat([v1, v2_rep], dim=1))
        return build_cache_from_pre_rope(model, kv_repaired, N_doc)

    SINK_SIZE = 4
    def build_post_sink_cache(d, patched_indices):
        N_doc = d["N_doc"]
        N_c1 = d["N_c1"]
        all_patched = set(range(SINK_SIZE)).union(set(patched_indices))
        kv_repaired = {}
        for l in range(num_layers):
            k1, v1 = d["kv_c1"][l]
            k2, v2 = d["kv_c2_iso"][l]
            k2_rep, v2_rep = k2.clone(), v2.clone()
            k_fp = d["kv_full"][l][0][:, N_c1:N_doc, :]
            v_fp = d["kv_full"][l][1][:, N_c1:N_doc, :]
            for idx in all_patched:
                k2_rep[:, idx, :] = k_fp[:, idx, :]
                v2_rep[:, idx, :] = v_fp[:, idx, :]
            kv_repaired[l] = (torch.cat([k1, k2_rep], dim=1), torch.cat([v1, v2_rep], dim=1))
        return build_cache_from_pre_rope(model, kv_repaired, N_doc)

    print("Pre-capturing states and computing Layer-1 mass-gated scores for 50 fixtures...", flush=True)
    pre_data = []
    
    for i in range(50):
        fix = fixtures[i]
        doc_a = fix["doc_A"]
        split_pos = fix["split_pos"]
        
        toks_doc = tokenizer(doc_a, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        N_doc = toks_doc.shape[1]
        toks_c1 = toks_doc[:, :split_pos]
        toks_c2 = toks_doc[:, split_pos:]
        N_c1 = toks_c1.shape[1]
        N_c2 = toks_c2.shape[1]
        
        cache_ref = DynamicCache()
        with torch.no_grad():
            out_fp = model(input_ids=toks_doc, past_key_values=cache_ref, output_attentions=True, use_cache=True)
            
        p_ref, log_p_ref = compute_ref_logits(model, cache_ref, cont_toks, N_doc)
        
        kv_full = capture_kv_from_ids(model, toks_doc)
        kv_c1 = capture_kv_from_ids(model, toks_c1)
        kv_c2_iso = capture_kv_from_ids(model, toks_c2)
        
        # Layer 1 attention matrix over full prefill: (1, num_heads, N_doc, N_doc)
        attn_l1 = out_fp.attentions[1][0].cpu().numpy() # (num_heads, N_doc, N_doc)
        
        # For each token t in C2 (indices N_c1 .. N_doc-1), compute total mass placed on C1 prefix (indices 0 .. N_c1-1)
        # Average across attention heads
        m_t_scores = np.zeros(N_c2, dtype=np.float32)
        for t_idx in range(N_c2):
            pos_doc = N_c1 + t_idx
            # mass on prefix [0:N_c1]
            mass_on_pfx = attn_l1[:, pos_doc, :N_c1].sum(axis=-1).mean()
            m_t_scores[t_idx] = float(mass_on_pfx)
            
        entry = {
            "id": i,
            "N_c1": N_c1,
            "N_c2": N_c2,
            "N_doc": N_doc,
            "p_ref": p_ref,
            "log_p_ref": log_p_ref,
            "kv_full": kv_full,
            "kv_c1": kv_c1,
            "kv_c2_iso": kv_c2_iso,
            "m_t_scores": m_t_scores
        }
        
        c_unrep = build_repaired_cache(entry, [])
        entry["kl_unrepaired"] = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_unrep, cont_toks, N_doc)
        
        c_sink_base = build_post_sink_cache(entry, [])
        entry["kl_post_sink_baseline"] = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_sink_base, cont_toks, N_doc)
        
        pre_data.append(entry)
        if (i + 1) % 10 == 0:
            print(f"  Pre-captured {i+1}/50 fixtures", flush=True)

    # Budgets: 1, 2, 5, 10, 20, 50%
    budgets = [1, 2, 5, 10, 20, 50]
    e16_raw_rows = []
    
    in_domain_results = {}
    post_sink_results = {}
    
    # Load E7 and E13 summary data to calculate fraction_of_achievable against measured oracles
    with open("results/E7_summary.json") as f:
        e7_data = json.load(f)
    with open("results/E13_summary.json") as f:
        e13_data = json.load(f)

    print("\n--- Evaluating Mass-Gated Selection across Budgets ---", flush=True)
    for budget in budgets:
        b_str = str(budget)
        
        # 1. In-domain evaluation
        kl_in_domain = []
        for i in range(50):
            d = pre_data[i]
            N_c2 = d["N_c2"]
            k_tokens = max(1, int(np.ceil((budget / 100.0) * N_c2)))
            p_idx = np.argsort(d["m_t_scores"])[-k_tokens:].tolist()
            c_rep = build_repaired_cache(d, p_idx)
            kl_val = compute_candidate_kl_from_ref(model, d["p_ref"], d["log_p_ref"], c_rep, cont_toks, d["N_doc"])
            kl_in_domain.append(kl_val)
            
            e16_raw_rows.append({
                "condition": "in_domain",
                "budget_pct": budget,
                "fixture_id": i,
                "kl_divergence": kl_val
            })
            
        m_in = float(np.mean(kl_in_domain))
        ci_in = bootstrap_ci(np.array(kl_in_domain), 10000)
        
        # Fraction of achievable in-domain
        unrep_m_in = e7_data["in_domain_matrix"]["unrepaired"][b_str]["mean_kl"]
        if b_str in e7_data["in_domain_matrix"]["greedy_kl_oracle"]:
            og_m_in = e7_data["in_domain_matrix"]["greedy_kl_oracle"][b_str]["mean_kl"]
            frac_achieve_greedy_in = (unrep_m_in - m_in) / (unrep_m_in - og_m_in)
        else:
            frac_achieve_greedy_in = None
            
        if b_str in e7_data["in_domain_matrix"]["oracle_marginal"]:
            om_m_in = e7_data["in_domain_matrix"]["oracle_marginal"][b_str]["mean_kl"]
            frac_achieve_marginal_in = (unrep_m_in - m_in) / (unrep_m_in - om_m_in)
        else:
            frac_achieve_marginal_in = None
            
        in_domain_results[b_str] = {
            "mean_kl": m_in,
            "ci_95": [float(ci_in[0]), float(ci_in[1])],
            "fraction_of_achievable_greedy": frac_achieve_greedy_in,
            "fraction_of_achievable_marginal": frac_achieve_marginal_in
        }
        
        # 2. Post-sink evaluation (budgets 1, 2, 5, 10, 20%)
        if budget in [1, 2, 5, 10, 20]:
            kl_post_sink = []
            for i in range(50):
                d = pre_data[i]
                N_c2 = d["N_c2"]
                cand_len = N_c2 - SINK_SIZE
                k_tokens = max(1, int(np.ceil((budget / 100.0) * cand_len)))
                cand_m = d["m_t_scores"][SINK_SIZE:]
                p_sub = np.argsort(cand_m)[-k_tokens:].tolist()
                p_idx = [SINK_SIZE + idx for idx in p_sub]
                c_rep = build_post_sink_cache(d, p_idx)
                kl_val = compute_candidate_kl_from_ref(model, d["p_ref"], d["log_p_ref"], c_rep, cont_toks, d["N_doc"])
                kl_post_sink.append(kl_val)
                
                e16_raw_rows.append({
                    "condition": "post_sink",
                    "budget_pct": budget,
                    "fixture_id": i,
                    "kl_divergence": kl_val
                })
                
            m_ps = float(np.mean(kl_post_sink))
            ci_ps = bootstrap_ci(np.array(kl_post_sink), 10000)
            
            unrep_m_ps = e13_data["post_sink_baseline_kl"]
            if b_str in e13_data["post_sink_matrix"]["greedy_kl_oracle"]:
                og_m_ps = e13_data["post_sink_matrix"]["greedy_kl_oracle"][b_str]["mean_kl"]
                frac_achieve_greedy_ps = (unrep_m_ps - m_ps) / (unrep_m_ps - og_m_ps)
            else:
                frac_achieve_greedy_ps = None
                
            if b_str in e13_data["post_sink_matrix"]["oracle_marginal"]:
                om_m_ps = e13_data["post_sink_matrix"]["oracle_marginal"][b_str]["mean_kl"]
                frac_achieve_marginal_ps = (unrep_m_ps - m_ps) / (unrep_m_ps - om_m_ps)
            else:
                frac_achieve_marginal_ps = None
                
            post_sink_results[b_str] = {
                "mean_kl": m_ps,
                "ci_95": [float(ci_ps[0]), float(ci_ps[1])],
                "fraction_of_achievable_greedy": frac_achieve_greedy_ps,
                "fraction_of_achievable_marginal": frac_achieve_marginal_ps
            }
            print(f"Budget {budget:2d}% | In-Domain KL = {m_in:.5f} (achieve = {frac_achieve_greedy_in}) | Post-Sink KL = {m_ps:.5f} (achieve = {frac_achieve_greedy_ps})", flush=True)
        else:
            print(f"Budget {budget:2d}% | In-Domain KL = {m_in:.5f} (achieve = {frac_achieve_greedy_in})", flush=True)

    # Overhead calculation:
    # Full cache per token = 28 layers * 2 (K, V) * 2 heads * 128 head_dim * 4 bytes = 57,344 bytes/token
    # Storing Layer-1 Q per token = 12 heads * 128 dim * 4 bytes = 6,144 bytes/token (10.7%)
    # Storing only Layer-1 attention scalar mass per token = 4 bytes/token (0.007%)
    cache_overhead_pct = (4.0 / 57344.0) * 100.0

    summary_e16 = {
        "experiment": "E16",
        "seed": 42,
        "wall_time_s": time.time() - t_start,
        "cache_overhead_pct": cache_overhead_pct,
        "in_domain_mass_gated": in_domain_results,
        "post_sink_mass_gated": post_sink_results
    }

    with open("results/E16_raw.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(e16_raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e16_raw_rows)
        
    with open("results/E16_summary.json", "w") as f:
        json.dump(summary_e16, f, indent=2)
        
    wall_time_total = time.time() - t_start
    print(f"\n==================================================", flush=True)
    print(f"E16 MASS-GATED SELECTION COMPLETE in {wall_time_total:.1f}s", flush=True)
    print(f"Peak RSS: {get_peak_rss_mb():.1f} MB", flush=True)
    print(f"==================================================", flush=True)

if __name__ == "__main__":
    run_e16()
