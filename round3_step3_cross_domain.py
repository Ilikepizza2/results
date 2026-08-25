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
from fixtures import build_fixtures, CROSS_DOMAIN_TEXTS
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

def run_e14():
    t_start = time.time()
    print("=" * 80, flush=True)
    print("ROUND 3 - STEP 3: E14 Cross-Domain Oracle & Achievable Repair Sweep", flush=True)
    print("=" * 80, flush=True)
    
    os.makedirs("results", exist_ok=True)
    
    model, tokenizer = setup_env()
    for p in model.parameters():
        p.requires_grad = False
    num_layers = model.config.num_hidden_layers
    device = model.device
    
    print("Building 50 fixtures across 10 contrast families...", flush=True)
    fixtures = build_fixtures(tokenizer, 50)
    
    cont_text = " Historical curators examine and document this cataloged item in museum archives."
    cont_toks = tokenizer(cont_text, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :25].to(device)
    
    # Helper to build cross-domain repaired cache
    def build_cross_cache(d, patched_indices):
        N_cross = d["N_cross"]
        N_pfx = d["N_pfx"]
        kv_cr = {}
        for l in range(num_layers):
            k1_n, v1_n = d["kv_pfx"][l]
            k2, v2 = d["kv_c2_iso"][l]
            k2_r, v2_r = k2.clone(), v2.clone()
            k_fp = d["kv_cross_fp"][l][0][:, N_pfx:N_cross, :]
            v_fp = d["kv_cross_fp"][l][1][:, N_pfx:N_cross, :]
            for idx in patched_indices:
                k2_r[:, idx, :] = k_fp[:, idx, :]
                v2_r[:, idx, :] = v_fp[:, idx, :]
            kv_cr[l] = (torch.cat([k1_n, k2_r], dim=1), torch.cat([v1_n, v2_r], dim=1))
        return build_cache_from_pre_rope(model, kv_cr, N_cross)

    print("Pre-capturing cross-domain states and precomputing reference distributions...", flush=True)
    pre_data = []
    for i in range(50):
        fix = fixtures[i]
        doc_a = fix["doc_A"]
        split_pos = fix["split_pos"]
        
        toks_doc = tokenizer(doc_a, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        toks_c2 = toks_doc[:, split_pos:]
        N_c2 = toks_c2.shape[1]
        
        cross_text = CROSS_DOMAIN_TEXTS[i % len(CROSS_DOMAIN_TEXTS)]
        toks_pfx = tokenizer(cross_text, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :180].to(device)
        N_pfx = toks_pfx.shape[1]
        
        toks_cross_full = torch.cat([toks_pfx, toks_c2], dim=1)
        N_cross = toks_cross_full.shape[1]
        
        cache_cross_ref = DynamicCache()
        with torch.no_grad():
            _ = model(input_ids=toks_cross_full, past_key_values=cache_cross_ref, use_cache=True)
        p_ref_cr, log_p_ref_cr = compute_ref_logits(model, cache_cross_ref, cont_toks, N_cross)
        
        kv_cross_fp = capture_kv_from_ids(model, toks_cross_full)
        kv_pfx = capture_kv_from_ids(model, toks_pfx)
        kv_c2_iso = capture_kv_from_ids(model, toks_c2)
        
        # Per-token delta on C2
        delta_matrix = np.zeros((num_layers, N_c2), dtype=np.float32)
        l1_deviations = np.zeros(N_c2, dtype=np.float32)
        for l in range(num_layers):
            k_iso_p, v_iso_p = kv_c2_iso[l]
            k_fp_c2 = kv_cross_fp[l][0][:, N_pfx:N_cross, :]
            v_fp_c2 = kv_cross_fp[l][1][:, N_pfx:N_cross, :]
            kv_iso_flat = torch.cat([k_iso_p, v_iso_p], dim=-1)
            kv_fp_flat = torch.cat([k_fp_c2, v_fp_c2], dim=-1)
            diff = torch.norm(kv_iso_flat - kv_fp_flat, p=2, dim=-1).mean(dim=0).cpu().numpy()
            mean_norm = float(torch.norm(kv_fp_flat, p=2, dim=-1).mean().item()) + 1e-8
            delta_matrix[l] = diff / mean_norm
            if l == 1:
                l1_deviations = diff
                
        token_deltas = delta_matrix.mean(axis=0)
        
        entry = {
            "id": i,
            "fix": fix,
            "N_pfx": N_pfx,
            "N_c2": N_c2,
            "N_cross": N_cross,
            "p_ref": p_ref_cr,
            "log_p_ref": log_p_ref_cr,
            "kv_cross_fp": kv_cross_fp,
            "kv_pfx": kv_pfx,
            "kv_c2_iso": kv_c2_iso,
            "delta_matrix": delta_matrix,
            "token_deltas": token_deltas,
            "l1_deviations": l1_deviations
        }
        
        # Unrepaired and full splice KL
        c_unrep = build_cross_cache(entry, [])
        entry["kl_unrepaired"] = compute_candidate_kl_from_ref(model, p_ref_cr, log_p_ref_cr, c_unrep, cont_toks, N_cross)
        
        c_full = build_cross_cache(entry, list(range(N_c2)))
        entry["kl_full_splice"] = compute_candidate_kl_from_ref(model, p_ref_cr, log_p_ref_cr, c_full, cont_toks, N_cross)
        
        pre_data.append(entry)
        if (i + 1) % 10 == 0:
            print(f"  Pre-captured {i+1}/50 cross-domain fixtures", flush=True)

    print(f"Cross-domain unrepaired mean KL: {np.mean([d['kl_unrepaired'] for d in pre_data]):.5f}", flush=True)

    # =========================================================================
    # Step 3a: Cross-domain marginal scan (N = 20 fixtures)
    # =========================================================================
    print("\n--- Running Cross-Domain Marginal Scan (N=20 fixtures) ---", flush=True)
    cross_marginal_profiles = {}
    token_0_gains = []
    total_gains = []
    
    for i in range(20):
        d = pre_data[i]
        N_c2 = d["N_c2"]
        p_ref, log_p_ref = d["p_ref"], d["log_p_ref"]
        N_cross = d["N_cross"]
        kl_base = d["kl_unrepaired"]
        
        gains = np.zeros(N_c2, dtype=np.float32)
        for t in range(N_c2):
            c_t = build_cross_cache(d, [t])
            kl_t = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_t, cont_toks, N_cross)
            gains[t] = kl_base - kl_t
            
        cross_marginal_profiles[i] = gains
        token_0_gains.append(float(gains[0]))
        total_gains.append(float(kl_base - d["kl_full_splice"]))
        print(f"  Cross Fixture {i+1:2d}/20 | token-0 gain={gains[0]:.5f} | max gain={np.max(gains):.5f} | total achievable={kl_base - d['kl_full_splice']:.5f}", flush=True)

    mean_token_0_share = float(np.mean(np.array(token_0_gains) / np.maximum(1e-6, np.array(total_gains))))
    print(f"\nCross-Domain Token-0 Marginal Gain as Share of Total Achievable: {mean_token_0_share*100:.2f}%", flush=True)

    # =========================================================================
    # Step 3b: Cross-domain pruned nested greedy (N = 10 fixtures, width 32)
    # =========================================================================
    print("\n--- Running Cross-Domain Pruned Nested Greedy Search (N=10 fixtures, width=32) ---", flush=True)
    cross_greedy_trajectories = {}
    
    for i in range(10):
        d = pre_data[i]
        N_c2 = d["N_c2"]
        p_ref, log_p_ref = d["p_ref"], d["log_p_ref"]
        N_cross = d["N_cross"]
        k_max = max(1, int(np.ceil(0.05 * N_c2)))
        
        selected = []
        remaining = list(range(N_c2))
        traj = {0: ([], d["kl_unrepaired"])}
        gains = cross_marginal_profiles[i]
        
        for step in range(1, k_max + 1):
            ranked_rem = sorted(remaining, key=lambda t: gains[t], reverse=True)[:32]
            best_cand, best_kl = None, 1e9
            for cand in ranked_rem:
                trial = selected + [cand]
                c_trial = build_cross_cache(d, trial)
                kl_val = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_trial, cont_toks, N_cross)
                if kl_val < best_kl:
                    best_kl = kl_val
                    best_cand = cand
            selected.append(best_cand)
            remaining.remove(best_cand)
            traj[step] = (list(selected), best_kl)
            
        cross_greedy_trajectories[i] = traj
        print(f"  Cross Greedy Fixture {i+1:2d}/10 | k={k_max} | Final KL={traj[k_max][1]:.5f} (selected: {selected[:5]}...)", flush=True)

    # =========================================================================
    # Step 3c: Full Budget Sweep Matrix on Cross-Domain Condition
    # Budgets: [1, 2, 5, 10, 20, 50]%
    # =========================================================================
    print("\n--- Running Cross-Domain Budget Sweep Matrix ---", flush=True)
    budgets = [1, 2, 5, 10, 20, 50]
    rules = ["unrepaired", "random", "epic_first_k", "layer1_rule", "delta_proxy", "full_splice", "oracle_marginal", "greedy_kl_oracle"]
    
    e14_raw_rows = []
    e14_matrix_summary = {r: {} for r in rules}
    
    for budget in budgets:
        b_str = str(budget)
        print(f"\nEvaluating Cross-Domain Budget: {budget}%", flush=True)
        
        for rule in rules:
            if rule == "greedy_kl_oracle" and budget not in [1, 2, 5]:
                continue
            if rule == "oracle_marginal":
                n_eval = 20
            elif rule == "greedy_kl_oracle":
                n_eval = 10
            else:
                n_eval = 50
                
            kl_eval_list = []
            
            for i in range(n_eval):
                d = pre_data[i]
                N_c2 = d["N_c2"]
                p_ref, log_p_ref = d["p_ref"], d["log_p_ref"]
                N_cross = d["N_cross"]
                k_tokens = max(1, int(np.ceil((budget / 100.0) * N_c2)))
                
                if rule == "unrepaired":
                    kl_val = d["kl_unrepaired"]
                elif rule == "full_splice":
                    kl_val = d["kl_full_splice"]
                elif rule == "epic_first_k":
                    p_idx = list(range(k_tokens))
                    c_rep = build_cross_cache(d, p_idx)
                    kl_val = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_rep, cont_toks, N_cross)
                elif rule == "layer1_rule":
                    p_idx = np.argsort(d["l1_deviations"])[-k_tokens:].tolist()
                    c_rep = build_cross_cache(d, p_idx)
                    kl_val = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_rep, cont_toks, N_cross)
                elif rule == "delta_proxy":
                    p_idx = np.argsort(d["token_deltas"])[-k_tokens:].tolist()
                    c_rep = build_cross_cache(d, p_idx)
                    kl_val = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_rep, cont_toks, N_cross)
                elif rule == "oracle_marginal":
                    gains = cross_marginal_profiles[i]
                    p_idx = np.argsort(gains)[-k_tokens:].tolist()
                    c_rep = build_cross_cache(d, p_idx)
                    kl_val = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_rep, cont_toks, N_cross)
                elif rule == "greedy_kl_oracle":
                    step_k = min(k_tokens, len(cross_greedy_trajectories[i]) - 1)
                    kl_val = cross_greedy_trajectories[i][step_k][1]
                elif rule == "random":
                    num_seeds = 10 if budget in [5, 10] else 5
                    rand_kls = []
                    for s in range(num_seeds):
                        rng_loc = random.Random(42 + s * 100 + i)
                        r_idx = rng_loc.sample(range(N_c2), k_tokens)
                        c_rand = build_cross_cache(d, r_idx)
                        rand_kls.append(compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_rand, cont_toks, N_cross))
                    kl_val = float(np.mean(rand_kls))
                    kl_eval_list.append(kl_val)
                    e14_raw_rows.append({
                        "budget_pct": budget,
                        "rule": rule,
                        "fixture_id": i,
                        "kl_divergence": kl_val,
                        "random_std": float(np.std(rand_kls))
                    })
                    continue
                    
                kl_eval_list.append(kl_val)
                e14_raw_rows.append({
                    "budget_pct": budget,
                    "rule": rule,
                    "fixture_id": i,
                    "kl_divergence": kl_val,
                    "random_std": 0.0
                })
                
            kl_arr = np.array(kl_eval_list)
            ci_kl = bootstrap_ci(kl_arr, 10000)
            mean_kl = float(np.mean(kl_arr))
            
            e14_matrix_summary[rule][b_str] = {
                "mean_kl": mean_kl,
                "ci_95": [float(ci_kl[0]), float(ci_kl[1])],
                "n": n_eval,
                "kl_array": kl_arr
            }
            print(f"  Cross Rule: {rule:<20} | Budget: {budget:2d}% | Mean KL = {mean_kl:.5f} [{ci_kl[0]:.5f}, {ci_kl[1]:.5f}]", flush=True)

    # Compute R11-compliant fractions of achievable against measured cross-domain oracles
    pairwise_comparisons = {}
    for budget in budgets:
        b_str = str(budget)
        epic_arr = e14_matrix_summary["epic_first_k"][b_str]["kl_array"]
        unrep_arr = e14_matrix_summary["unrepaired"][b_str]["kl_array"]
        
        pairwise_comparisons[b_str] = {}
        for rule in rules:
            if b_str not in e14_matrix_summary[rule]:
                continue
            rule_arr = e14_matrix_summary[rule][b_str]["kl_array"]
            n_match = min(len(rule_arr), len(epic_arr))
            diff_arr = rule_arr[:n_match] - epic_arr[:n_match]
            t_stat, p_val_t = stats.ttest_rel(rule_arr[:n_match], epic_arr[:n_match])
            
            if "oracle_marginal" in e14_matrix_summary and b_str in e14_matrix_summary["oracle_marginal"]:
                om_arr = e14_matrix_summary["oracle_marginal"][b_str]["kl_array"]
                unrep_m20 = float(np.mean(unrep_arr[:20]))
                rule_m20 = float(np.mean(rule_arr[:20]))
                om_m20 = float(np.mean(om_arr))
                denom_om = unrep_m20 - om_m20
                frac_achievable_marginal = (unrep_m20 - rule_m20) / denom_om if denom_om > 1e-7 else None
            else:
                frac_achievable_marginal = None
                
            if "greedy_kl_oracle" in e14_matrix_summary and b_str in e14_matrix_summary["greedy_kl_oracle"]:
                og_arr = e14_matrix_summary["greedy_kl_oracle"][b_str]["kl_array"]
                unrep_m10 = float(np.mean(unrep_arr[:10]))
                rule_m10 = float(np.mean(rule_arr[:10]))
                og_m10 = float(np.mean(og_arr))
                denom_og = unrep_m10 - og_m10
                frac_achievable_greedy = (unrep_m10 - rule_m10) / denom_og if denom_og > 1e-7 else None
            else:
                frac_achievable_greedy = None
                
            diff_ci = bootstrap_ci(diff_arr, 10000)
            pairwise_comparisons[b_str][rule] = {
                "mean_diff_vs_epic": float(np.mean(diff_arr)),
                "diff_ci_95": [float(diff_ci[0]), float(diff_ci[1])],
                "paired_t_stat": float(t_stat),
                "paired_p_val_t": float(p_val_t),
                "fraction_of_achievable_marginal": frac_achievable_marginal,
                "fraction_of_achievable_greedy": frac_achievable_greedy
            }

    for r in rules:
        for b_str in e14_matrix_summary[r]:
            del e14_matrix_summary[r][b_str]["kl_array"]

    # Write E14 artifacts
    with open("results/E14_raw.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(e14_raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e14_raw_rows)
        
    marginal_export = {str(k): v.tolist() for k, v in cross_marginal_profiles.items()}
    
    summary_e14 = {
        "experiment": "E14",
        "seed": 42,
        "wall_time_s": time.time() - t_start,
        "token_0_marginal_gain_share_of_achievable": mean_token_0_share,
        "cross_domain_matrix": e14_matrix_summary,
        "pairwise_vs_epic": pairwise_comparisons,
        "cross_marginal_profiles_20fixtures": marginal_export
    }
    
    with open("results/E14_summary.json", "w") as f:
        json.dump(summary_e14, f, indent=2)
        
    wall_time_total = time.time() - t_start
    print(f"\n==================================================", flush=True)
    print(f"E14 CROSS-DOMAIN ORACLE COMPLETE in {wall_time_total:.1f}s", flush=True)
    print(f"Peak RSS: {get_peak_rss_mb():.1f} MB", flush=True)
    print(f"==================================================", flush=True)

if __name__ == "__main__":
    run_e14()
