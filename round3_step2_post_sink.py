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

def gini(array):
    """Calculate the Gini coefficient of a numpy array."""
    array = np.asarray(array, dtype=np.float64).flatten()
    if np.amin(array) < 0:
        array -= np.amin(array)
    array += 1e-12
    array = np.sort(array)
    index = np.arange(1, array.shape[0] + 1)
    n = array.shape[0]
    return float(((np.sum((2 * index - n  - 1) * array)) / (n * np.sum(array))))

def run_e13():
    t_start = time.time()
    print("=" * 80, flush=True)
    print("ROUND 3 - STEP 2: E13 The Post-Sink Oracle & Selection Sweep", flush=True)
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
    
    SINK_SIZE = 4 # tokens 0..3 in C2 are restored by default in post-sink baseline
    
    # Helper to build post-sink repaired cache:
    # In C2, positions 0..3 are always patched from kv_full, plus any additional patched_indices (subset of 4..N_c2-1)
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

    print("Pre-capturing KV states and precomputing reference distributions for 50 fixtures...", flush=True)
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
            _ = model(input_ids=toks_doc, past_key_values=cache_ref, use_cache=True)
        p_ref, log_p_ref = compute_ref_logits(model, cache_ref, cont_toks, N_doc)
        
        kv_full = capture_kv_from_ids(model, toks_doc)
        kv_c1 = capture_kv_from_ids(model, toks_c1)
        kv_c2_iso = capture_kv_from_ids(model, toks_c2)
        
        # Pre-RoPE delta and layer1 deviations after sink positions (4..N_c2-1)
        delta_matrix = np.zeros((num_layers, N_c2), dtype=np.float32)
        l1_deviations = np.zeros(N_c2, dtype=np.float32)
        for l in range(num_layers):
            k_iso_p, v_iso_p = kv_c2_iso[l]
            k_full_p, v_full_p = kv_full[l]
            k_fp_c2 = k_full_p[:, N_c1 : N_doc, :]
            v_fp_c2 = v_full_p[:, N_c1 : N_doc, :]
            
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
            "toks_doc": toks_doc,
            "toks_c1": toks_c1,
            "toks_c2": toks_c2,
            "N_doc": N_doc,
            "N_c1": N_c1,
            "N_c2": N_c2,
            "p_ref": p_ref,
            "log_p_ref": log_p_ref,
            "kv_full": kv_full,
            "kv_c1": kv_c1,
            "kv_c2_iso": kv_c2_iso,
            "delta_matrix": delta_matrix,
            "token_deltas": token_deltas,
            "l1_deviations": l1_deviations
        }
        
        # Post-sink baseline KL (only positions 0..3 repaired)
        c_sink_base = build_post_sink_cache(entry, [])
        entry["kl_post_sink_baseline"] = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_sink_base, cont_toks, N_doc)
        
        # Full splice KL
        c_full = build_post_sink_cache(entry, list(range(SINK_SIZE, N_c2)))
        entry["kl_full_splice"] = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_full, cont_toks, N_doc)
        
        pre_data.append(entry)
        if (i + 1) % 10 == 0:
            print(f"  Pre-captured {i+1}/50 fixtures", flush=True)

    print(f"Post-sink baseline mean KL: {np.mean([d['kl_post_sink_baseline'] for d in pre_data]):.5f}", flush=True)

    # =========================================================================
    # Step 2a: Post-sink marginal scan (N = 20 fixtures)
    # =========================================================================
    print("\n--- Running Post-Sink Marginal Scan (N=20 fixtures) ---", flush=True)
    post_sink_marginal_profiles = {} # fixture_id -> np.array of length N_c2
    
    concentration_ginis = []
    concentration_top_decile = []
    concentration_neg_fraction = []
    concentration_neg_pos_ratio = []
    concentration_recalls = {k: [] for k in [1, 2, 5, 10, 20]}
    
    for i in range(20):
        d = pre_data[i]
        N_c2 = d["N_c2"]
        p_ref, log_p_ref = d["p_ref"], d["log_p_ref"]
        N_doc = d["N_doc"]
        kl_sink_base = d["kl_post_sink_baseline"]
        
        gains = np.zeros(N_c2, dtype=np.float32)
        # Positions 0..3 are already in sink base, so their incremental gain over base is 0.0
        for t in range(SINK_SIZE, N_c2):
            c_t = build_post_sink_cache(d, [t])
            kl_t = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_t, cont_toks, N_doc)
            gains[t] = kl_sink_base - kl_t
            
        post_sink_marginal_profiles[i] = gains
        
        # Concentration metrics over candidate tokens (4..N_c2-1)
        cand_gains = gains[SINK_SIZE:]
        g_val = gini(cand_gains)
        concentration_ginis.append(g_val)
        
        sorted_cand = np.argsort(cand_gains)[::-1]
        top_10pct_n = max(1, int(np.ceil(0.10 * len(cand_gains))))
        top_decile_m = float(np.sum(np.maximum(0, cand_gains[sorted_cand[:top_10pct_n]])))
        total_pos_m = float(np.sum(np.maximum(0, cand_gains))) + 1e-8
        top_decile_share = top_decile_m / total_pos_m
        concentration_top_decile.append(top_decile_share)
        
        neg_count = float(np.sum(cand_gains < 0))
        neg_frac = neg_count / float(len(cand_gains))
        concentration_neg_fraction.append(neg_frac)
        
        total_neg_m = float(np.sum(np.abs(cand_gains[cand_gains < 0])))
        neg_pos_ratio = total_neg_m / total_pos_m
        concentration_neg_pos_ratio.append(neg_pos_ratio)
        
        # Recall@k against position
        for k in [1, 2, 5, 10, 20]:
            k_n = max(1, int(np.ceil((k / 100.0) * len(cand_gains))))
            top_k_idx = set(sorted_cand[:k_n])
            first_k_pos = set(range(k_n))
            rec_k = len(top_k_idx.intersection(first_k_pos)) / float(k_n)
            concentration_recalls[k].append(rec_k)
            
        print(f"  Fixture {i+1:2d}/20 | max gain={np.max(cand_gains):.5f} | neg_frac={neg_frac*100:.1f}% | Gini={g_val:.4f} | top_decile={top_decile_share*100:.1f}%", flush=True)

    # =========================================================================
    # Step 2b: Pruned nested greedy on post-sink baseline (N = 10 fixtures, width 32)
    # =========================================================================
    print("\n--- Running Post-Sink Pruned Nested Greedy Search (N=10 fixtures, width=32) ---", flush=True)
    post_sink_greedy_trajectories = {}
    
    for i in range(10):
        d = pre_data[i]
        N_c2 = d["N_c2"]
        p_ref, log_p_ref = d["p_ref"], d["log_p_ref"]
        N_doc = d["N_doc"]
        k_max = max(1, int(np.ceil(0.05 * N_c2)))
        
        selected = []
        remaining = list(range(SINK_SIZE, N_c2))
        traj = {0: ([], d["kl_post_sink_baseline"])}
        gains = post_sink_marginal_profiles[i]
        
        for step in range(1, k_max + 1):
            ranked_rem = sorted(remaining, key=lambda t: gains[t], reverse=True)[:32]
            best_cand, best_kl = None, 1e9
            for cand in ranked_rem:
                trial = selected + [cand]
                c_trial = build_post_sink_cache(d, trial)
                kl_val = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_trial, cont_toks, N_doc)
                if kl_val < best_kl:
                    best_kl = kl_val
                    best_cand = cand
            selected.append(best_cand)
            remaining.remove(best_cand)
            traj[step] = (list(selected), best_kl)
            
        post_sink_greedy_trajectories[i] = traj
        print(f"  Greedy Fixture {i+1:2d}/10 | k={k_max} | Final KL={traj[k_max][1]:.5f} (selected: {selected[:5]}...)", flush=True)

    # =========================================================================
    # Step 2c: Full Budget Sweep Matrix on Post-Sink Baseline
    # Budgets: [1, 2, 5, 10, 20]%
    # =========================================================================
    print("\n--- Running Post-Sink Full Budget Sweep Matrix ---", flush=True)
    budgets = [1, 2, 5, 10, 20]
    rules = ["unrepaired_sink_only", "random", "epic_first_k", "layer1_rule", "delta_proxy", "full_splice", "oracle_marginal", "greedy_kl_oracle"]
    
    e13_raw_rows = []
    e13_matrix_summary = {r: {} for r in rules}
    
    for budget in budgets:
        b_str = str(budget)
        print(f"\nEvaluating Post-Sink Budget: {budget}%", flush=True)
        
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
                N_doc = d["N_doc"]
                
                # Budget k tokens out of candidate tokens (N_c2 - SINK_SIZE)
                cand_len = N_c2 - SINK_SIZE
                k_tokens = max(1, int(np.ceil((budget / 100.0) * cand_len)))
                
                if rule == "unrepaired_sink_only":
                    kl_val = d["kl_post_sink_baseline"]
                elif rule == "full_splice":
                    kl_val = d["kl_full_splice"]
                elif rule == "epic_first_k":
                    p_idx = list(range(SINK_SIZE, SINK_SIZE + k_tokens))
                    c_rep = build_post_sink_cache(d, p_idx)
                    kl_val = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_rep, cont_toks, N_doc)
                elif rule == "layer1_rule":
                    cand_l1 = d["l1_deviations"][SINK_SIZE:]
                    p_sub = np.argsort(cand_l1)[-k_tokens:].tolist()
                    p_idx = [SINK_SIZE + idx for idx in p_sub]
                    c_rep = build_post_sink_cache(d, p_idx)
                    kl_val = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_rep, cont_toks, N_doc)
                elif rule == "delta_proxy":
                    cand_d = d["token_deltas"][SINK_SIZE:]
                    p_sub = np.argsort(cand_d)[-k_tokens:].tolist()
                    p_idx = [SINK_SIZE + idx for idx in p_sub]
                    c_rep = build_post_sink_cache(d, p_idx)
                    kl_val = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_rep, cont_toks, N_doc)
                elif rule == "oracle_marginal":
                    gains = post_sink_marginal_profiles[i][SINK_SIZE:]
                    p_sub = np.argsort(gains)[-k_tokens:].tolist()
                    p_idx = [SINK_SIZE + idx for idx in p_sub]
                    c_rep = build_post_sink_cache(d, p_idx)
                    kl_val = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_rep, cont_toks, N_doc)
                elif rule == "greedy_kl_oracle":
                    step_k = min(k_tokens, len(post_sink_greedy_trajectories[i]) - 1)
                    kl_val = post_sink_greedy_trajectories[i][step_k][1]
                elif rule == "random":
                    num_seeds = 10 if budget in [5, 10] else 5
                    rand_kls = []
                    for s in range(num_seeds):
                        rng_loc = random.Random(42 + s * 100 + i)
                        r_sub = rng_loc.sample(range(cand_len), k_tokens)
                        r_idx = [SINK_SIZE + idx for idx in r_sub]
                        c_rand = build_post_sink_cache(d, r_idx)
                        rand_kls.append(compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_rand, cont_toks, N_doc))
                    kl_val = float(np.mean(rand_kls))
                    kl_eval_list.append(kl_val)
                    e13_raw_rows.append({
                        "budget_pct": budget,
                        "rule": rule,
                        "fixture_id": i,
                        "kl_divergence": kl_val,
                        "random_std": float(np.std(rand_kls))
                    })
                    continue
                    
                kl_eval_list.append(kl_val)
                e13_raw_rows.append({
                    "budget_pct": budget,
                    "rule": rule,
                    "fixture_id": i,
                    "kl_divergence": kl_val,
                    "random_std": 0.0
                })
                
            kl_arr = np.array(kl_eval_list)
            ci_kl = bootstrap_ci(kl_arr, 10000)
            mean_kl = float(np.mean(kl_arr))
            
            e13_matrix_summary[rule][b_str] = {
                "mean_kl": mean_kl,
                "ci_95": [float(ci_kl[0]), float(ci_kl[1])],
                "n": n_eval,
                "kl_array": kl_arr
            }
            print(f"  Post-Sink Rule: {rule:<22} | Budget: {budget:2d}% | Mean KL = {mean_kl:.5f} [{ci_kl[0]:.5f}, {ci_kl[1]:.5f}]", flush=True)

    # Calculate R11-compliant fraction_of_achievable against measured oracles
    pairwise_comparisons = {}
    for budget in budgets:
        b_str = str(budget)
        epic_arr = e13_matrix_summary["epic_first_k"][b_str]["kl_array"]
        unrep_arr = e13_matrix_summary["unrepaired_sink_only"][b_str]["kl_array"]
        
        pairwise_comparisons[b_str] = {}
        for rule in rules:
            if b_str not in e13_matrix_summary[rule]:
                continue
            rule_arr = e13_matrix_summary[rule][b_str]["kl_array"]
            n_match = min(len(rule_arr), len(epic_arr))
            diff_arr = rule_arr[:n_match] - epic_arr[:n_match]
            t_stat, p_val_t = stats.ttest_rel(rule_arr[:n_match], epic_arr[:n_match])
            
            # Fraction of achievable vs measured oracle_marginal (N=20)
            if "oracle_marginal" in e13_matrix_summary and b_str in e13_matrix_summary["oracle_marginal"]:
                om_arr = e13_matrix_summary["oracle_marginal"][b_str]["kl_array"]
                unrep_m20 = float(np.mean(unrep_arr[:20]))
                rule_m20 = float(np.mean(rule_arr[:20]))
                om_m20 = float(np.mean(om_arr))
                denom_om = unrep_m20 - om_m20
                frac_achievable_marginal = (unrep_m20 - rule_m20) / denom_om if denom_om > 1e-7 else None
            else:
                frac_achievable_marginal = None
                
            # Fraction of achievable vs measured greedy_kl_oracle (N=10)
            if "greedy_kl_oracle" in e13_matrix_summary and b_str in e13_matrix_summary["greedy_kl_oracle"]:
                og_arr = e13_matrix_summary["greedy_kl_oracle"][b_str]["kl_array"]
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

    # greedy_reduction / marginal_reduction at 5% on N=10
    greedy_5_m10 = float(np.mean(e13_matrix_summary["greedy_kl_oracle"]["5"]["kl_array"]))
    marginal_5_m10 = float(np.mean(e13_matrix_summary["oracle_marginal"]["5"]["kl_array"][:10]))
    unrep_5_m10 = float(np.mean(e13_matrix_summary["unrepaired_sink_only"]["5"]["kl_array"][:10]))
    red_greedy = unrep_5_m10 - greedy_5_m10
    red_marginal = unrep_5_m10 - marginal_5_m10
    ratio_greedy_vs_marginal_5pct = red_greedy / red_marginal if red_marginal > 1e-7 else 1.0
    print(f"\nPost-Sink Greedy(5%) / Marginal(5%) Reduction Ratio on N=10: {ratio_greedy_vs_marginal_5pct:.4f}", flush=True)

    for r in rules:
        for b_str in e13_matrix_summary[r]:
            del e13_matrix_summary[r][b_str]["kl_array"]

    # Write E13 artifacts
    with open("results/E13_raw.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(e13_raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e13_raw_rows)
        
    marginal_export = {str(k): v.tolist() for k, v in post_sink_marginal_profiles.items()}
    
    summary_e13 = {
        "experiment": "E13",
        "seed": 42,
        "wall_time_s": time.time() - t_start,
        "sink_size": SINK_SIZE,
        "post_sink_baseline_kl": float(np.mean([d["kl_post_sink_baseline"] for d in pre_data])),
        "concentration_metrics": {
            "mean_gini": float(np.mean(concentration_ginis)),
            "mean_top_decile_share": float(np.mean(concentration_top_decile)),
            "mean_fraction_negative_gain": float(np.mean(concentration_neg_fraction)),
            "mean_negative_to_positive_mass_ratio": float(np.mean(concentration_neg_pos_ratio)),
            "recall_at_1": float(np.mean(concentration_recalls[1])),
            "recall_at_2": float(np.mean(concentration_recalls[2])),
            "recall_at_5": float(np.mean(concentration_recalls[5])),
            "recall_at_10": float(np.mean(concentration_recalls[10])),
            "recall_at_20": float(np.mean(concentration_recalls[20]))
        },
        "ratio_greedy_vs_marginal_reduction_5pct": ratio_greedy_vs_marginal_5pct,
        "post_sink_matrix": e13_matrix_summary,
        "pairwise_vs_epic": pairwise_comparisons,
        "post_sink_marginal_profiles_20fixtures": marginal_export
    }
    
    with open("results/E13_summary.json", "w") as f:
        json.dump(summary_e13, f, indent=2)
        
    wall_time_total = time.time() - t_start
    print(f"\n==================================================", flush=True)
    print(f"E13 POST-SINK ORACLE COMPLETE in {wall_time_total:.1f}s", flush=True)
    print(f"Peak RSS: {get_peak_rss_mb():.1f} MB", flush=True)
    print(f"==================================================", flush=True)

if __name__ == "__main__":
    run_e13()
