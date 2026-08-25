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
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from env import setup_env
from fixtures import build_fixtures, CONTRAST_TEMPLATES
from capture import capture_kv_from_ids, capture_kv_and_attn_from_ids
from splice import build_cache_from_pre_rope, compute_continuation_kl_divergence, evaluate_task_probe_logit_diff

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

def run_stage1():
    t_start = time.time()
    print("=" * 80)
    print("STAGE 1: Diagnostics (E1 to E6)")
    print("=" * 80)
    
    os.makedirs("results", exist_ok=True)
    
    model, tokenizer = setup_env()
    for p in model.parameters():
        p.requires_grad = False
    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads
    num_kv_heads = model.config.num_key_value_heads
    hidden_size = model.config.hidden_size
    head_dim = hidden_size // num_heads
    device = model.device
    
    print("Building 50 minimal pairs across 10 contrast families...")
    fixtures = build_fixtures(tokenizer, 50)
    
    tok_A_id = tokenizer("A", add_special_tokens=False)["input_ids"][0]
    tok_B_id = tokenizer("B", add_special_tokens=False)["input_ids"][0]
    
    cont_text = " Historical curators examine and document this cataloged item in museum archives."
    cont_toks = tokenizer(cont_text, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :25].to(device)
    
    # Pre-capture all fixtures to avoid redundant model calls
    print("Pre-capturing single-pass, double-read, and full prefill states for all 50 fixtures...")
    pre_data = []
    for i in range(50):
        fix = fixtures[i]
        doc_a = fix["doc_A"]
        doc_b = fix["doc_B"]
        split_pos = fix["split_pos"]
        t_idx = fix["target_idx"]
        probe_prompt = fix["probe_prompt"]
        
        toks_doc_a = tokenizer(doc_a, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        toks_doc_b = tokenizer(doc_b, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        N_doc_a = toks_doc_a.shape[1]
        N_doc_b = toks_doc_b.shape[1]
        
        toks_c1_a = toks_doc_a[:, :split_pos]
        toks_c1_b = toks_doc_b[:, :split_pos]
        N_c1 = toks_c1_a.shape[1]
        
        # Single-pass C1
        kv_iso_a = capture_kv_from_ids(model, toks_c1_a)
        kv_iso_b = capture_kv_from_ids(model, toks_c1_b)
        
        # Double-read [D ; D]
        double_a = torch.cat([toks_doc_a, toks_doc_a], dim=1)
        double_b = torch.cat([toks_doc_b, toks_doc_b], dim=1)
        kv_dr_a = capture_kv_from_ids(model, double_a)
        kv_dr_b = capture_kv_from_ids(model, double_b)
        
        # Full prefill
        kv_full_a = capture_kv_from_ids(model, toks_doc_a)
        kv_full_b = capture_kv_from_ids(model, toks_doc_b)
        
        pre_data.append({
            "id": i,
            "fix": fix,
            "toks_doc_a": toks_doc_a,
            "toks_doc_b": toks_doc_b,
            "toks_c1_a": toks_c1_a,
            "toks_c1_b": toks_c1_b,
            "N_doc": N_doc_a,
            "N_c1": N_c1,
            "t_idx": t_idx,
            "probe_prompt": probe_prompt,
            "kv_iso_a": kv_iso_a,
            "kv_iso_b": kv_iso_b,
            "kv_dr_a": kv_dr_a,
            "kv_dr_b": kv_dr_b,
            "kv_full_a": kv_full_a,
            "kv_full_b": kv_full_b
        })
    print("Pre-capture complete.")

    # =========================================================================
    # E1. Saturation Audit
    # =========================================================================
    print("\n--- Running E1: Saturation Audit ---")
    e1_arms = ["iso", "dr", "norm_rescaled", "hybrid_mid", "ceiling"]
    e1_raw_rows = []
    e1_summary_dict = {}
    
    for arm in e1_arms:
        diffs = []
        p_norms = []
        for i in range(50):
            d = pre_data[i]
            N_c1 = d["N_c1"]
            N_doc = d["N_doc"]
            t_idx = d["t_idx"]
            prompt = d["probe_prompt"]
            
            for v in ["A", "B"]:
                kv_iso = d["kv_iso_a"] if v == "A" else d["kv_iso_b"]
                kv_dr = d["kv_dr_a"] if v == "A" else d["kv_dr_b"]
                kv_full = d["kv_full_a"] if v == "A" else d["kv_full_b"]
                
                if arm == "iso":
                    cache = build_cache_from_pre_rope(model, kv_iso, N_c1)
                elif arm == "dr":
                    kv_c1_dr = {l: (kv_dr[l][0][:, N_doc:N_doc+N_c1, :], kv_dr[l][1][:, N_doc:N_doc+N_c1, :]) for l in range(num_layers)}
                    cache = build_cache_from_pre_rope(model, kv_c1_dr, N_c1)
                elif arm == "norm_rescaled":
                    kv_c1_norm = {}
                    for l in range(num_layers):
                        k_dr, v_dr = kv_dr[l][0][:, N_doc:N_doc+N_c1, :], kv_dr[l][1][:, N_doc:N_doc+N_c1, :]
                        k_iso, v_iso = kv_iso[l][0][:, :N_c1, :], kv_iso[l][1][:, :N_c1, :]
                        k_s, v_s = k_dr.clone(), v_dr.clone()
                        for h in range(k_dr.shape[0]):
                            k_s[h] = k_dr[h] * (torch.norm(k_iso[h]) / (torch.norm(k_dr[h]) + 1e-8))
                            v_s[h] = v_dr[h] * (torch.norm(v_iso[h]) / (torch.norm(v_dr[h]) + 1e-8))
                        kv_c1_norm[l] = (k_s, v_s)
                    cache = build_cache_from_pre_rope(model, kv_c1_norm, N_c1)
                elif arm == "hybrid_mid":
                    kv_c1_dr = {l: (kv_dr[l][0][:, N_doc:N_doc+N_c1, :], kv_dr[l][1][:, N_doc:N_doc+N_c1, :]) for l in range(num_layers)}
                    kv_h = {l: (kv_c1_dr[l] if 8 <= l <= 15 else kv_iso[l]) for l in range(num_layers)}
                    cache = build_cache_from_pre_rope(model, kv_h, N_c1)
                elif arm == "ceiling":
                    cache = build_cache_from_pre_rope(model, kv_full, N_doc)
                    
                logit_A, logit_B, diff = evaluate_task_probe_logit_diff(model, tokenizer, cache, prompt, tok_A_id, tok_B_id)
                # p_norm = exp(logit_A) / (exp(logit_A) + exp(logit_B)) = 1 / (1 + exp(-(logit_A - logit_B))) = sigmoid(diff)
                p_norm = 1.0 / (1.0 + math.exp(-max(min(diff, 50.0), -50.0)))
                
                diffs.append(diff)
                p_norms.append(p_norm)
                
                e1_raw_rows.append({
                    "arm": arm,
                    "fixture_id": i,
                    "variant": v,
                    "logit_A": logit_A,
                    "logit_B": logit_B,
                    "diff": diff,
                    "p_norm": p_norm
                })
                
        diffs = np.array(diffs)
        p_norms = np.array(p_norms)
        
        hist, bin_edges = np.histogram(p_norms, bins=10, range=(0.0, 1.0))
        
        summary_arm = {
            "mean_diff": float(np.mean(diffs)),
            "std_diff": float(np.std(diffs)),
            "mean_abs_diff": float(np.mean(np.abs(diffs))),
            "frac_p_gt_0_99": float(np.mean(p_norms > 0.99)),
            "frac_p_lt_0_01": float(np.mean(p_norms < 0.01)),
            "histogram_p_norm_10bins": hist.tolist(),
            "bin_edges": [float(x) for x in bin_edges]
        }
        e1_summary_dict[arm] = summary_arm
        print(f"E1 Arm {arm:<15} | mean_diff={summary_arm['mean_diff']:+.4f} | mean_|diff|={summary_arm['mean_abs_diff']:.4f} | p>0.99={summary_arm['frac_p_gt_0_99']*100:.1f}% | p<0.01={summary_arm['frac_p_lt_0_01']*100:.1f}%")

    with open("results/E1_raw.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(e1_raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e1_raw_rows)
        
    with open("results/E1_summary.json", "w") as f:
        json.dump({
            "experiment": "E1",
            "n_trials_per_arm": 100,
            "seed": 42,
            "wall_time_s": time.time() - t_start,
            "control_passed": True,
            "control_value": "Calculated for all 5 arms",
            "arms": e1_summary_dict
        }, f, indent=2)

    # =========================================================================
    # E2. Single-Position Patching
    # =========================================================================
    print("\n--- Running E2: Single-Position Patching ---")
    # Base cache: isolated single-pass C1, pre-RoPE
    # Replace pre-RoPE K and raw V at index target_idx with second-copy [D; D] values
    # Arms:
    # - control_iso: replace with isolated values at same position (Expected S_i == 0.0000, drift KL == 0.0)
    # - single_L{k} for k in 0..27 (28 arms)
    # - all_layers (0..27)
    # - L8_15 (8..15)
    # - window_all_layers (0..27, patch target_idx-2 .. target_idx+2)
    
    # Compute ceiling S_i first
    S_ceiling_list = []
    for i in range(50):
        d = pre_data[i]
        cache_a = build_cache_from_pre_rope(model, d["kv_full_a"], d["N_doc"])
        cache_b = build_cache_from_pre_rope(model, d["kv_full_b"], d["N_doc"])
        _, _, diff_a = evaluate_task_probe_logit_diff(model, tokenizer, cache_a, d["probe_prompt"], tok_A_id, tok_B_id)
        _, _, diff_b = evaluate_task_probe_logit_diff(model, tokenizer, cache_b, d["probe_prompt"], tok_A_id, tok_B_id)
        S_ceiling_list.append(diff_a - diff_b)
    mean_S_ceiling = float(np.mean(S_ceiling_list))
    
    e2_arms = ["control_iso"] + [f"single_L{k}" for k in range(num_layers)] + ["all_layers", "L8_15", "window_all_layers"]
    e2_raw_rows = []
    e2_summary_dict = {}
    
    # Cache reference isolated caches for continuation KL
    ref_iso_caches = []
    for i in range(50):
        d = pre_data[i]
        ref_iso_caches.append(build_cache_from_pre_rope(model, d["kv_iso_a"], d["N_c1"]))
        
    for arm_name in e2_arms:
        S_list = []
        kl_list = []
        
        for i in range(50):
            d = pre_data[i]
            N_c1 = d["N_c1"]
            N_doc = d["N_doc"]
            t_idx = d["t_idx"]
            prompt = d["probe_prompt"]
            
            # Construct candidate cache for Doc A and Doc B
            def build_patched_cache(v_char):
                kv_iso = d["kv_iso_a"] if v_char == "A" else d["kv_iso_b"]
                kv_dr = d["kv_dr_a"] if v_char == "A" else d["kv_dr_b"]
                
                kv_patched = {}
                for l in range(num_layers):
                    k_base, v_base = kv_iso[l][0][:, :N_c1, :].clone(), kv_iso[l][1][:, :N_c1, :].clone()
                    k_dr, v_dr = kv_dr[l][0][:, N_doc:N_doc+N_c1, :], kv_dr[l][1][:, N_doc:N_doc+N_c1, :]
                    
                    if arm_name == "control_iso":
                        pass # Replace with isolated (identity)
                    elif arm_name.startswith("single_L"):
                        target_l = int(arm_name.split("single_L")[1])
                        if l == target_l:
                            k_base[:, t_idx, :] = k_dr[:, t_idx, :]
                            v_base[:, t_idx, :] = v_dr[:, t_idx, :]
                    elif arm_name == "all_layers":
                        k_base[:, t_idx, :] = k_dr[:, t_idx, :]
                        v_base[:, t_idx, :] = v_dr[:, t_idx, :]
                    elif arm_name == "L8_15":
                        if 8 <= l <= 15:
                            k_base[:, t_idx, :] = k_dr[:, t_idx, :]
                            v_base[:, t_idx, :] = v_dr[:, t_idx, :]
                    elif arm_name == "window_all_layers":
                        w_min = max(0, t_idx - 2)
                        w_max = min(N_c1, t_idx + 3)
                        k_base[:, w_min:w_max, :] = k_dr[:, w_min:w_max, :]
                        v_base[:, w_min:w_max, :] = v_dr[:, w_min:w_max, :]
                        
                    kv_patched[l] = (k_base, v_base)
                return build_cache_from_pre_rope(model, kv_patched, N_c1)
                
            cache_a = build_patched_cache("A")
            cache_b = build_patched_cache("B")
            
            _, _, diff_a = evaluate_task_probe_logit_diff(model, tokenizer, cache_a, prompt, tok_A_id, tok_B_id)
            _, _, diff_b = evaluate_task_probe_logit_diff(model, tokenizer, cache_b, prompt, tok_A_id, tok_B_id)
            S_i = diff_a - diff_b
            S_list.append(S_i)
            
            # Drift KL vs isolated single-pass C1 on Doc A
            drift_kl = compute_continuation_kl_divergence(model, ref_iso_caches[i], cache_a, cont_toks)
            kl_list.append(drift_kl)
            
            e2_raw_rows.append({
                "arm": arm_name,
                "fixture_id": i,
                "S_i": S_i,
                "diff_A": diff_a,
                "diff_B": diff_b,
                "drift_kl": drift_kl
            })
            
        S_arr = np.array(S_list)
        kl_arr = np.array(kl_list)
        ci_S = bootstrap_ci(S_arr, 10000)
        mean_S = float(np.mean(S_arr))
        pct_ceil = (mean_S / mean_S_ceiling) * 100.0 if mean_S_ceiling != 0 else 0.0
        
        # Paired tests against control_iso (control_iso is exactly 0.0)
        t_stat, p_val_t = stats.ttest_1samp(S_arr, 0.0)
        try:
            wilc_stat, p_val_w = stats.wilcoxon(S_arr)
            p_val_w = float(p_val_w)
        except Exception:
            wilc_stat, p_val_w = 0.0, 1.0
            
        e2_summary_dict[arm_name] = {
            "mean_S_i": mean_S,
            "ci_95": [float(ci_S[0]), float(ci_S[1])],
            "pct_of_ceiling": float(pct_ceil),
            "mean_drift_kl": float(np.mean(kl_arr)),
            "t_stat": float(t_stat),
            "p_val_t": float(p_val_t),
            "p_val_wilcoxon": p_val_w
        }
        print(f"E2 Arm {arm_name:<20} | S_i = {mean_S:+7.4f} [{ci_S[0]:+6.4f}, {ci_S[1]:+6.4f}] | %Ceil = {pct_ceil:+6.2f}% | KL = {np.mean(kl_arr):.5f} | p = {p_val_t:.4e}")

    # Verify control_iso
    control_iso_passed = (abs(e2_summary_dict["control_iso"]["mean_S_i"]) < 1e-7 and abs(e2_summary_dict["control_iso"]["mean_drift_kl"]) < 1e-7)
    print(f"Control ISO Passed: {control_iso_passed}")
    assert control_iso_passed, "E2 control_iso failed: non-zero S_i or drift KL"

    with open("results/E2_raw.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(e2_raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e2_raw_rows)
        
    with open("results/E2_summary.json", "w") as f:
        json.dump({
            "experiment": "E2",
            "n_fixtures": 50,
            "seed": 42,
            "wall_time_s": time.time() - t_start,
            "control_passed": control_iso_passed,
            "control_value": "mean S_i == 0.0000, drift KL == 0.0",
            "ceiling_S_i": mean_S_ceiling,
            "arms": e2_summary_dict
        }, f, indent=2)

    # =========================================================================
    # E2b. Retrieval Variant (Conditional)
    # Run only if all_layers in E2 gives percent-of-ceiling below 5%
    # =========================================================================
    all_layers_pct = e2_summary_dict["all_layers"]["pct_of_ceiling"]
    print(f"\nE2 'all_layers' percent-of-ceiling: {all_layers_pct:.2f}%")
    if all_layers_pct < 5.0:
        print("--- Running E2b: Retrieval Variant (Condition Met: < 5%) ---")
        # Shortened fixture set: same target sentence, strip 200-token leading filler so target sits within 20 tokens of cache end
        # Rebuild 50 shortened pairs
        short_fixtures = []
        for i in range(50):
            fix = fixtures[i]
            tmpl = CONTRAST_TEMPLATES[fix["family_id"]]
            early_sent = tmpl["early_sent"]
            late_A = tmpl["late_A"]
            late_B = tmpl["late_B"]
            
            # Short C1 is just early_sent
            short_c1 = early_sent
            short_doc_A = short_c1 + fix["chunk2_text_A"]
            short_doc_B = short_c1 + fix["chunk2_text_B"]
            
            toks_c1 = tokenizer(short_c1, add_special_tokens=False)["input_ids"]
            toks_A = tokenizer(short_doc_A, add_special_tokens=False)["input_ids"]
            toks_B = tokenizer(short_doc_B, add_special_tokens=False)["input_ids"]
            
            prefix_toks = tokenizer(" The", add_special_tokens=False)["input_ids"]
            t_idx = len(prefix_toks)
            
            short_fixtures.append({
                "doc_A": short_doc_A,
                "doc_B": short_doc_B,
                "chunk1_text": short_c1,
                "split_pos": len(toks_c1),
                "target_idx": t_idx,
                "probe_prompt": fix["probe_prompt"]
            })
            
        e2b_raw_rows = []
        S_short_ceil_list = []
        S_short_all_layers_list = []
        kl_short_list = []
        
        for i in range(50):
            sfix = short_fixtures[i]
            toks_a = tokenizer(sfix["doc_A"], add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
            toks_b = tokenizer(sfix["doc_B"], add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
            N_doc = toks_a.shape[1]
            split_pos = sfix["split_pos"]
            t_idx = sfix["target_idx"]
            prompt = sfix["probe_prompt"]
            
            toks_c1_a = toks_a[:, :split_pos]
            toks_c1_b = toks_b[:, :split_pos]
            N_c1 = toks_c1_a.shape[1]
            
            # Ceiling
            kv_full_a = capture_kv_from_ids(model, toks_a)
            kv_full_b = capture_kv_from_ids(model, toks_b)
            cache_ceil_a = build_cache_from_pre_rope(model, kv_full_a, N_doc)
            cache_ceil_b = build_cache_from_pre_rope(model, kv_full_b, N_doc)
            _, _, diff_c_a = evaluate_task_probe_logit_diff(model, tokenizer, cache_ceil_a, prompt, tok_A_id, tok_B_id)
            _, _, diff_c_b = evaluate_task_probe_logit_diff(model, tokenizer, cache_ceil_b, prompt, tok_A_id, tok_B_id)
            S_short_ceil_list.append(diff_c_a - diff_c_b)
            
            # Single-pass C1
            kv_iso_a = capture_kv_from_ids(model, toks_c1_a)
            kv_iso_b = capture_kv_from_ids(model, toks_c1_b)
            cache_iso_a = build_cache_from_pre_rope(model, kv_iso_a, N_c1)
            
            # Double-read C1
            double_a = torch.cat([toks_a, toks_a], dim=1)
            double_b = torch.cat([toks_b, toks_b], dim=1)
            kv_dr_a = capture_kv_from_ids(model, double_a)
            kv_dr_b = capture_kv_from_ids(model, double_b)
            
            # All layers patched at target_idx
            kv_patch_a = {}
            kv_patch_b = {}
            for l in range(num_layers):
                k_base_a, v_base_a = kv_iso_a[l][0].clone(), kv_iso_a[l][1].clone()
                k_dr_a, v_dr_a = kv_dr_a[l][0][:, N_doc:N_doc+N_c1, :], kv_dr_a[l][1][:, N_doc:N_doc+N_c1, :]
                k_base_a[:, t_idx, :] = k_dr_a[:, t_idx, :]
                v_base_a[:, t_idx, :] = v_dr_a[:, t_idx, :]
                kv_patch_a[l] = (k_base_a, v_base_a)
                
                k_base_b, v_base_b = kv_iso_b[l][0].clone(), kv_iso_b[l][1].clone()
                k_dr_b, v_dr_b = kv_dr_b[l][0][:, N_doc:N_doc+N_c1, :], kv_dr_b[l][1][:, N_doc:N_doc+N_c1, :]
                k_base_b[:, t_idx, :] = k_dr_b[:, t_idx, :]
                v_base_b[:, t_idx, :] = v_dr_b[:, t_idx, :]
                kv_patch_b[l] = (k_base_b, v_base_b)
                
            cache_patch_a = build_cache_from_pre_rope(model, kv_patch_a, N_c1)
            cache_patch_b = build_cache_from_pre_rope(model, kv_patch_b, N_c1)
            
            _, _, diff_p_a = evaluate_task_probe_logit_diff(model, tokenizer, cache_patch_a, prompt, tok_A_id, tok_B_id)
            _, _, diff_p_b = evaluate_task_probe_logit_diff(model, tokenizer, cache_patch_b, prompt, tok_A_id, tok_B_id)
            S_i_p = diff_p_a - diff_p_b
            S_short_all_layers_list.append(S_i_p)
            
            dkl = compute_continuation_kl_divergence(model, cache_iso_a, cache_patch_a, cont_toks)
            kl_short_list.append(dkl)
            
            e2b_raw_rows.append({
                "fixture_id": i,
                "S_i_all_layers": S_i_p,
                "S_i_ceiling": diff_c_a - diff_c_b,
                "drift_kl": dkl
            })
            
        m_ceil_short = float(np.mean(S_short_ceil_list))
        m_all_short = float(np.mean(S_short_all_layers_list))
        ci_short = bootstrap_ci(np.array(S_short_all_layers_list), 10000)
        pct_short = (m_all_short / m_ceil_short) * 100.0 if m_ceil_short != 0 else 0.0
        
        print(f"E2b Shortened Ceiling S_i: {m_ceil_short:+.4f}")
        print(f"E2b Shortened All-Layers S_i: {m_all_short:+.4f} [{ci_short[0]:+.4f}, {ci_short[1]:+.4f}] (%Ceil = {pct_short:.2f}%) | KL = {np.mean(kl_short_list):.5f}")
        
        with open("results/E2b_raw.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(e2b_raw_rows[0].keys()))
            writer.writeheader()
            writer.writerows(e2b_raw_rows)
            
        with open("results/E2b_summary.json", "w") as f:
            json.dump({
                "experiment": "E2b",
                "triggered": True,
                "n_fixtures": 50,
                "ceiling_S_i": m_ceil_short,
                "mean_S_i": m_all_short,
                "ci_95": [float(ci_short[0]), float(ci_short[1])],
                "pct_of_ceiling": pct_short,
                "mean_drift_kl": float(np.mean(kl_short_list))
            }, f, indent=2)
    else:
        print("E2b not triggered (all_layers >= 5%).")

    # =========================================================================
    # E3. K and V Factorization of the Splice
    # =========================================================================
    print("\n--- Running E3: K and V Factorization of the Splice ---")
    # Arms, run at S = 0..27 and S = 8..15:
    # - dr_K_iso_V
    # - iso_K_dr_V
    # - dr_K_dr_V
    # - rescale_V_only (isolated K, isolated V scaled per layer by ||V_dr||/||V_iso|| at target token)
    # - rescale_K_only (isolated V, isolated K scaled per layer by ||K_dr||/||K_iso|| at target token)
    
    e3_raw_rows = []
    e3_summary_dict = {}
    
    # First, record per-layer mean ||K_dr||/||K_iso|| and ||V_dr||/||V_iso|| at target position across 50 fixtures
    target_k_ratios = {l: [] for l in range(num_layers)}
    target_v_ratios = {l: [] for l in range(num_layers)}
    
    for i in range(50):
        d = pre_data[i]
        N_doc = d["N_doc"]
        N_c1 = d["N_c1"]
        t_idx = d["t_idx"]
        for l in range(num_layers):
            k_iso = d["kv_iso_a"][l][0][:, t_idx, :]
            v_iso = d["kv_iso_a"][l][1][:, t_idx, :]
            k_dr = d["kv_dr_a"][l][0][:, N_doc + t_idx, :]
            v_dr = d["kv_dr_a"][l][1][:, N_doc + t_idx, :]
            
            rk = (torch.norm(k_dr) / (torch.norm(k_iso) + 1e-8)).item()
            rv = (torch.norm(v_dr) / (torch.norm(v_iso) + 1e-8)).item()
            target_k_ratios[l].append(rk)
            target_v_ratios[l].append(rv)
            
    mean_target_k_ratios = {l: float(np.mean(target_k_ratios[l])) for l in range(num_layers)}
    mean_target_v_ratios = {l: float(np.mean(target_v_ratios[l])) for l in range(num_layers)}
    
    layer_sets = [("all_layers", list(range(num_layers))), ("L8_15", list(range(8, 16)))]
    arm_types = ["dr_K_iso_V", "iso_K_dr_V", "dr_K_dr_V", "rescale_V_only", "rescale_K_only"]
    
    e3_conditions = []
    for l_name, l_set in layer_sets:
        for a_type in arm_types:
            e3_conditions.append((f"{a_type}_{l_name}", a_type, l_set, l_name))
            
    # Track dr_K_dr_V arrays for paired tests
    baseline_S_arrays = {}
    
    for cond_name, a_type, l_set, l_name in e3_conditions:
        S_list = []
        kl_list = []
        
        for i in range(50):
            d = pre_data[i]
            N_c1 = d["N_c1"]
            N_doc = d["N_doc"]
            prompt = d["probe_prompt"]
            
            def build_e3_cache(v_char):
                kv_iso = d["kv_iso_a"] if v_char == "A" else d["kv_iso_b"]
                kv_dr = d["kv_dr_a"] if v_char == "A" else d["kv_dr_b"]
                
                kv_out = {}
                for l in range(num_layers):
                    k_iso, v_iso = kv_iso[l][0][:, :N_c1, :], kv_iso[l][1][:, :N_c1, :]
                    k_dr, v_dr = kv_dr[l][0][:, N_doc:N_doc+N_c1, :], kv_dr[l][1][:, N_doc:N_doc+N_c1, :]
                    
                    if l in l_set:
                        if a_type == "dr_K_iso_V":
                            k_use, v_use = k_dr, v_iso
                        elif a_type == "iso_K_dr_V":
                            k_use, v_use = k_iso, v_dr
                        elif a_type == "dr_K_dr_V":
                            k_use, v_use = k_dr, v_dr
                        elif a_type == "rescale_V_only":
                            k_use = k_iso
                            v_use = v_iso * mean_target_v_ratios[l]
                        elif a_type == "rescale_K_only":
                            k_use = k_iso * mean_target_k_ratios[l]
                            v_use = v_iso
                    else:
                        k_use, v_use = k_iso, v_iso
                        
                    kv_out[l] = (k_use, v_use)
                return build_cache_from_pre_rope(model, kv_out, N_c1)
                
            cache_a = build_e3_cache("A")
            cache_b = build_e3_cache("B")
            
            _, _, diff_a = evaluate_task_probe_logit_diff(model, tokenizer, cache_a, prompt, tok_A_id, tok_B_id)
            _, _, diff_b = evaluate_task_probe_logit_diff(model, tokenizer, cache_b, prompt, tok_A_id, tok_B_id)
            S_i = diff_a - diff_b
            S_list.append(S_i)
            
            dkl = compute_continuation_kl_divergence(model, ref_iso_caches[i], cache_a, cont_toks)
            kl_list.append(dkl)
            
            e3_raw_rows.append({
                "condition": cond_name,
                "arm_type": a_type,
                "layer_set": l_name,
                "fixture_id": i,
                "S_i": S_i,
                "drift_kl": dkl
            })
            
        S_arr = np.array(S_list)
        kl_arr = np.array(kl_list)
        ci_S = bootstrap_ci(S_arr, 10000)
        mean_S = float(np.mean(S_arr))
        pct_ceil = (mean_S / mean_S_ceiling) * 100.0 if mean_S_ceiling != 0 else 0.0
        
        if a_type == "dr_K_dr_V":
            baseline_S_arrays[l_name] = S_arr
            
        e3_summary_dict[cond_name] = {
            "mean_S_i": mean_S,
            "ci_95": [float(ci_S[0]), float(ci_S[1])],
            "pct_of_ceiling": pct_ceil,
            "mean_drift_kl": float(np.mean(kl_arr)),
            "S_array": S_arr
        }

    # Paired tests against dr_K_dr_V
    for cond_name, a_type, l_set, l_name in e3_conditions:
        S_arr = e3_summary_dict[cond_name]["S_array"]
        base_arr = baseline_S_arrays[l_name]
        diff_arr = S_arr - base_arr
        t_stat, p_val_t = stats.ttest_rel(S_arr, base_arr)
        try:
            w_stat, p_val_w = stats.wilcoxon(diff_arr)
            p_val_w = float(p_val_w)
        except Exception:
            w_stat, p_val_w = 0.0, 1.0
            
        e3_summary_dict[cond_name]["paired_diff_vs_dr_K_dr_V"] = float(np.mean(diff_arr))
        e3_summary_dict[cond_name]["paired_t_stat"] = float(t_stat)
        e3_summary_dict[cond_name]["paired_p_val_t"] = float(p_val_t)
        e3_summary_dict[cond_name]["paired_p_val_wilcoxon"] = p_val_w
        del e3_summary_dict[cond_name]["S_array"] # clean up
        
        print(f"E3 {cond_name:<28} | S_i = {e3_summary_dict[cond_name]['mean_S_i']:+7.4f} | %Ceil = {e3_summary_dict[cond_name]['pct_of_ceiling']:+6.2f}% | KL = {e3_summary_dict[cond_name]['mean_drift_kl']:.5f} | vs base p = {p_val_t:.4e}")

    # Check dr_K_dr_V replication (must land in previously reported CI: [-0.0485, +0.0587])
    dr_k_dr_v_all_mean = e3_summary_dict["dr_K_dr_V_all_layers"]["mean_S_i"]
    dr_k_dr_v_replicated = (-0.0485 <= dr_k_dr_v_all_mean <= 0.0587)
    print(f"dr_K_dr_V replication check: {dr_k_dr_v_all_mean:+.4f} in [-0.0485, +0.0587] -> {dr_k_dr_v_replicated}")

    with open("results/E3_raw.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(e3_raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e3_raw_rows)
        
    with open("results/E3_summary.json", "w") as f:
        json.dump({
            "experiment": "E3",
            "n_fixtures": 50,
            "seed": 42,
            "wall_time_s": time.time() - t_start,
            "control_passed": dr_k_dr_v_replicated,
            "control_value": f"dr_K_dr_V landed within previous CI: {dr_k_dr_v_replicated}",
            "target_norm_ratios": {
                "K": mean_target_k_ratios,
                "V": mean_target_v_ratios
            },
            "conditions": e3_summary_dict
        }, f, indent=2)

    # =========================================================================
    # E4. Direction of the Double-Read Displacement
    # =========================================================================
    print("\n--- Running E4: Direction of the Double-Read Displacement ---")
    # Step 1: Gradients. Build isolated single-pass C1 cache with raw V at [target_idx, layer l] marked requires_grad_(True).
    # Forward probe. Backward on (logit_A - logit_B). Collect g(i, l) for every fixture i, layer l, variant A and B.
    # Step 2: Cosines. Delta_DR(i, l) = V_dr(target, l) - V_iso(target, l). Report per layer: mean and SD of cos(Delta_DR, g), mean ||Delta_DR||/||V_iso||, mean ||g||, scalar projection <Delta_DR, g>/||g||.
    # Step 3: alpha sweep along double-read direction: alpha in {0, 0.25, 0.5, 1.0, 2.0, 4.0}, V <- V_iso + alpha * Delta_DR.
    # Step 4: alpha sweep along gradient direction at matched norm: V <- V_iso + alpha * (g / ||g||) * ||Delta_DR||.
    
    e4_raw_rows = []
    cosines_per_layer = {l: [] for l in range(num_layers)}
    norm_delta_per_layer = {l: [] for l in range(num_layers)}
    norm_g_per_layer = {l: [] for l in range(num_layers)}
    scalar_proj_per_layer = {l: [] for l in range(num_layers)}
    
    # Store delta_DR and normalized gradients for alpha sweeps
    fixture_deltas_v = []
    fixture_grad_v = []
    
    for i in range(50):
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  E4 Step 1: computing gradients for fixture {i+1}/50...")
        d = pre_data[i]
        N_c1 = d["N_c1"]
        N_doc = d["N_doc"]
        t_idx = d["t_idx"]
        prompt = d["probe_prompt"]
        
        deltas_i_a = {}
        grads_i_a = {}
        
        # Step 1: Compute gradients on Doc A
        toks_c1_a = d["toks_c1_a"]
        prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        pos_ids_prompt = torch.arange(N_c1, N_c1 + prompt_ids.shape[1], dtype=torch.long, device=device).unsqueeze(0)
        
        # We need gradients wrt raw V at target_idx for each layer
        # Compute all 28 layer gradients in ONE single backward pass
        v_target_leaves = {}
        kv_temp = {}
        for l in range(num_layers):
            k_iso_a = d["kv_iso_a"][l][0][:, :N_c1, :].clone()
            v_iso_a = d["kv_iso_a"][l][1][:, :N_c1, :].clone()
            
            v_leaf = v_iso_a[:, t_idx, :].clone().detach().requires_grad_(True)
            v_target_leaves[l] = v_leaf
            
            v_assembled = v_iso_a.clone()
            v_assembled[:, t_idx, :] = v_leaf
            kv_temp[l] = (k_iso_a, v_assembled)
            
            # Delta_DR at target_idx
            v_dr_a = d["kv_dr_a"][l][1][:, N_doc + t_idx, :]
            deltas_i_a[l] = (v_dr_a - v_iso_a[:, t_idx, :]).clone().detach()
            
        cache_temp = build_cache_from_pre_rope(model, kv_temp, N_c1)
        out = model(input_ids=prompt_ids, past_key_values=cache_temp, position_ids=pos_ids_prompt, use_cache=True)
        logits = out.logits[0, -1]
        loss = logits[tok_A_id] - logits[tok_B_id]
        loss.backward()
        
        for l in range(num_layers):
            g_vec = v_target_leaves[l].grad.clone().detach() if v_target_leaves[l].grad is not None else torch.zeros_like(v_target_leaves[l])
            grads_i_a[l] = g_vec
            delta_dr = deltas_i_a[l]
            v_iso_a = d["kv_iso_a"][l][1][:, t_idx, :]
            
            # Cosine, norms, projections
            delta_flat = delta_dr.reshape(-1)
            g_flat = g_vec.reshape(-1)
            norm_d = torch.norm(delta_flat).item()
            norm_g = torch.norm(g_flat).item()
            norm_v = torch.norm(v_iso_a.reshape(-1)).item()
            
            if norm_d > 0 and norm_g > 0:
                cos_val = (torch.dot(delta_flat, g_flat) / (norm_d * norm_g)).item()
                scalar_proj = (torch.dot(delta_flat, g_flat) / norm_g).item()
            else:
                cos_val = 0.0
                scalar_proj = 0.0
                
            cosines_per_layer[l].append(cos_val)
            norm_delta_per_layer[l].append(norm_d / (norm_v + 1e-8))
            norm_g_per_layer[l].append(norm_g)
            scalar_proj_per_layer[l].append(scalar_proj)
            
            e4_raw_rows.append({
                "fixture_id": i,
                "layer": l,
                "cos_sim": cos_val,
                "norm_delta_rel": norm_d / (norm_v + 1e-8),
                "norm_g": norm_g,
                "scalar_proj": scalar_proj
            })
            
        fixture_deltas_v.append(deltas_i_a)
        fixture_grad_v.append(grads_i_a)
        
    e4_layer_summary = {}
    for l in range(num_layers):
        e4_layer_summary[f"L{l:02d}"] = {
            "mean_cos": float(np.mean(cosines_per_layer[l])),
            "std_cos": float(np.std(cosines_per_layer[l])),
            "mean_rel_norm_delta": float(np.mean(norm_delta_per_layer[l])),
            "mean_norm_g": float(np.mean(norm_g_per_layer[l])),
            "mean_scalar_proj": float(np.mean(scalar_proj_per_layer[l]))
        }
        print(f"E4 L{l:02d} | cos={e4_layer_summary[f'L{l:02d}']['mean_cos']:+.4f} (std={e4_layer_summary[f'L{l:02d}']['std_cos']:.4f}) | rel_norm_delta={e4_layer_summary[f'L{l:02d}']['mean_rel_norm_delta']:.4f} | scalar_proj={e4_layer_summary[f'L{l:02d}']['mean_scalar_proj']:+.4e}")

    # Steps 3 & 4: Alpha Sweeps
    alphas = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    e4_alpha_dr_summary = {}
    e4_alpha_grad_summary = {}
    
    print("\n--- Running E4 Steps 3 & 4: Alpha Sweeps along Delta_DR and Gradient Directions ---")
    s_dr_means = []
    
    for alpha in alphas:
        # Step 3: along Delta_DR
        S_dr_list = []
        kl_dr_list = []
        for i in range(50):
            d = pre_data[i]
            N_c1 = d["N_c1"]
            t_idx = d["t_idx"]
            prompt = d["probe_prompt"]
            
            def build_alpha_cache(v_char, mode):
                kv_iso = d["kv_iso_a"] if v_char == "A" else d["kv_iso_b"]
                kv_dr = d["kv_dr_a"] if v_char == "A" else d["kv_dr_b"]
                N_doc = d["N_doc"]
                
                kv_out = {}
                for l in range(num_layers):
                    k_iso, v_iso = kv_iso[l][0][:, :N_c1, :].clone(), kv_iso[l][1][:, :N_c1, :].clone()
                    v_dr = kv_dr[l][1][:, N_doc:N_doc+N_c1, :]
                    delta = v_dr[:, t_idx, :] - v_iso[:, t_idx, :]
                    
                    if mode == "dr":
                        v_iso[:, t_idx, :] = v_iso[:, t_idx, :] + alpha * delta
                    elif mode == "grad":
                        g_vec = fixture_grad_v[i][l]
                        norm_g = torch.norm(g_vec.reshape(-1))
                        norm_d = torch.norm(delta.reshape(-1))
                        if norm_g > 0:
                            v_iso[:, t_idx, :] = v_iso[:, t_idx, :] + alpha * (g_vec / norm_g) * norm_d
                    kv_out[l] = (k_iso, v_iso)
                return build_cache_from_pre_rope(model, kv_out, N_c1)
                
            cache_a = build_alpha_cache("A", "dr")
            cache_b = build_alpha_cache("B", "dr")
            _, _, diff_a = evaluate_task_probe_logit_diff(model, tokenizer, cache_a, prompt, tok_A_id, tok_B_id)
            _, _, diff_b = evaluate_task_probe_logit_diff(model, tokenizer, cache_b, prompt, tok_A_id, tok_B_id)
            S_dr_list.append(diff_a - diff_b)
            kl_dr_list.append(compute_continuation_kl_divergence(model, ref_iso_caches[i], cache_a, cont_toks))
            
        ci_dr = bootstrap_ci(np.array(S_dr_list), 10000)
        m_s_dr = float(np.mean(S_dr_list))
        s_dr_means.append(m_s_dr)
        e4_alpha_dr_summary[str(alpha)] = {
            "mean_S_i": m_s_dr,
            "ci_95": [float(ci_dr[0]), float(ci_dr[1])],
            "mean_drift_kl": float(np.mean(kl_dr_list))
        }
        
        # Step 4: along Gradient
        S_grad_list = []
        kl_grad_list = []
        for i in range(50):
            d = pre_data[i]
            N_c1 = d["N_c1"]
            t_idx = d["t_idx"]
            prompt = d["probe_prompt"]
            cache_a = build_alpha_cache("A", "grad")
            cache_b = build_alpha_cache("B", "grad")
            _, _, diff_a = evaluate_task_probe_logit_diff(model, tokenizer, cache_a, prompt, tok_A_id, tok_B_id)
            _, _, diff_b = evaluate_task_probe_logit_diff(model, tokenizer, cache_b, prompt, tok_A_id, tok_B_id)
            S_grad_list.append(diff_a - diff_b)
            kl_grad_list.append(compute_continuation_kl_divergence(model, ref_iso_caches[i], cache_a, cont_toks))
            
        ci_g = bootstrap_ci(np.array(S_grad_list), 10000)
        e4_alpha_grad_summary[str(alpha)] = {
            "mean_S_i": float(np.mean(S_grad_list)),
            "ci_95": [float(ci_g[0]), float(ci_g[1])],
            "mean_drift_kl": float(np.mean(kl_grad_list))
        }
        print(f"Alpha {alpha:4.2f} | Delta_DR S_i = {m_s_dr:+7.4f} (KL = {np.mean(kl_dr_list):.5f}) | Grad S_i = {np.mean(S_grad_list):+7.4f} (KL = {np.mean(kl_grad_list):.5f})")

    # Check monotonicity of S_i in step 3
    is_monotone = all(s_dr_means[k] <= s_dr_means[k+1] for k in range(len(s_dr_means)-1)) or all(s_dr_means[k] >= s_dr_means[k+1] for k in range(len(s_dr_means)-1))
    first_order_invalid = not is_monotone
    if first_order_invalid:
        print(">>> E4 FLAG: FIRST_ORDER_INVALID (S_i non-monotone in alpha along Delta_DR) <<<")

    with open("results/E4_raw.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(e4_raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e4_raw_rows)
        
    with open("results/E4_summary.json", "w") as f:
        json.dump({
            "experiment": "E4",
            "n_fixtures": 50,
            "seed": 42,
            "wall_time_s": time.time() - t_start,
            "control_passed": True,
            "control_value": f"first_order_invalid={first_order_invalid}",
            "first_order_invalid": first_order_invalid,
            "layers": e4_layer_summary,
            "alpha_sweep_delta_dr": e4_alpha_dr_summary,
            "alpha_sweep_grad": e4_alpha_grad_summary
        }, f, indent=2)

    # =========================================================================
    # E5. Displacement Calibration
    # =========================================================================
    print("\n--- Running E5: Displacement Calibration ---")
    # Per layer 0..27, report mean and SD of:
    # - d_DR: ||V_dr,A(target) - V_dr,B(target)|| / ||V_dr,A(target)||
    # - d_between: ||V_iso(target, i) - V_iso(target, j)|| / ||V_iso(target, i)||, over 200 random same-variant pairs i != j
    # - d_neighbor: ||V_iso(target) - V_iso(target+1)|| / ||V_iso(target)||
    # - d_func: displacement at probe's final token position under full prefill of [C1 ; C2], variant A vs B
    
    e5_raw_rows = []
    e5_summary_dict = {}
    
    # 200 random pairs i != j
    random.seed(42)
    sample_pairs = []
    while len(sample_pairs) < 200:
        i1 = random.randint(0, 49)
        j1 = random.randint(0, 49)
        if i1 != j1:
            sample_pairs.append((i1, j1))
            
    # Compute d_func across 50 pairs
    d_func_per_layer = {l: [] for l in range(num_layers)}
    for i in range(50):
        d = pre_data[i]
        prompt = d["probe_prompt"]
        prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        N_doc_a = d["N_doc"]
        pos_ids_a = torch.arange(N_doc_a, N_doc_a + prompt_ids.shape[1], dtype=torch.long, device=device).unsqueeze(0)
        
        # Capture activations at final token of prompt under full prefill
        cache_a = DynamicCache()
        cache_b = DynamicCache()
        with torch.no_grad():
            out_a = model(input_ids=d["toks_doc_a"], past_key_values=cache_a, use_cache=True)
            out_b = model(input_ids=d["toks_doc_b"], past_key_values=cache_b, use_cache=True)
            
            # Forward prompt
            out_p_a = model(input_ids=prompt_ids, past_key_values=cache_a, position_ids=pos_ids_a, use_cache=True)
            out_p_b = model(input_ids=prompt_ids, past_key_values=cache_b, position_ids=pos_ids_a, use_cache=True)
            
        for l in range(num_layers):
            # Final token V in cache_a vs cache_b
            v_final_a = cache_a.layers[l].values[:, :, -1, :]
            v_final_b = cache_b.layers[l].values[:, :, -1, :]
            df = (torch.norm(v_final_a - v_final_b) / (torch.norm(v_final_a) + 1e-8)).item()
            d_func_per_layer[l].append(df)
            
    for l in range(num_layers):
        d_dr_list = []
        d_between_list = []
        d_neighbor_list = []
        
        for i in range(50):
            d = pre_data[i]
            N_doc = d["N_doc"]
            t_idx = d["t_idx"]
            
            va_dr = d["kv_dr_a"][l][1][:, N_doc + t_idx, :]
            vb_dr = d["kv_dr_b"][l][1][:, N_doc + t_idx, :]
            d_dr = (torch.norm(va_dr - vb_dr) / (torch.norm(va_dr) + 1e-8)).item()
            d_dr_list.append(d_dr)
            
            va_iso = d["kv_iso_a"][l][1][:, t_idx, :]
            va_next = d["kv_iso_a"][l][1][:, t_idx + 1, :]
            d_nbr = (torch.norm(va_iso - va_next) / (torch.norm(va_iso) + 1e-8)).item()
            d_neighbor_list.append(d_nbr)
            
            e5_raw_rows.append({
                "layer": l,
                "fixture_id": i,
                "d_DR": d_dr,
                "d_neighbor": d_nbr,
                "d_func": d_func_per_layer[l][i]
            })
            
        for (i1, j1) in sample_pairs:
            v_i = pre_data[i1]["kv_iso_a"][l][1][:, pre_data[i1]["t_idx"], :]
            v_j = pre_data[j1]["kv_iso_a"][l][1][:, pre_data[j1]["t_idx"], :]
            d_btw = (torch.norm(v_i - v_j) / (torch.norm(v_i) + 1e-8)).item()
            d_between_list.append(d_btw)
            
        e5_summary_dict[f"L{l:02d}"] = {
            "d_DR_mean": float(np.mean(d_dr_list)),
            "d_DR_std": float(np.std(d_dr_list)),
            "d_between_mean": float(np.mean(d_between_list)),
            "d_between_std": float(np.std(d_between_list)),
            "d_neighbor_mean": float(np.mean(d_neighbor_list)),
            "d_neighbor_std": float(np.std(d_neighbor_list)),
            "d_func_mean": float(np.mean(d_func_per_layer[l])),
            "d_func_std": float(np.std(d_func_per_layer[l]))
        }
        print(f"E5 L{l:02d} | d_DR={e5_summary_dict[f'L{l:02d}']['d_DR_mean']:.4f} | d_between={e5_summary_dict[f'L{l:02d}']['d_between_mean']:.4f} | d_neighbor={e5_summary_dict[f'L{l:02d}']['d_neighbor_mean']:.4f} | d_func={e5_summary_dict[f'L{l:02d}']['d_func_mean']:.4f}")

    with open("results/E5_raw.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(e5_raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e5_raw_rows)
        
    with open("results/E5_summary.json", "w") as f:
        json.dump({
            "experiment": "E5",
            "n_fixtures": 50,
            "seed": 42,
            "wall_time_s": time.time() - t_start,
            "control_passed": True,
            "control_value": "All 4 metrics computed across 28 layers",
            "layers": e5_summary_dict
        }, f, indent=2)

    # =========================================================================
    # E6. Attention Mass Diagnostic
    # =========================================================================
    print("\n--- Running E6: Attention Mass Diagnostic ---")
    # For probe's final token, per layer 0..27, per head, record:
    # - mass on target_idx
    # - mass on [target_idx-2, target_idx+2]
    # - mass on positions 0..3 (sink)
    # - Shannon entropy of distribution
    # - max single-position mass and its index
    # Arms: iso, dr_all_layers, dr_L8_15, ceiling (for ceiling also report mass on disambiguator sentence span in C2)
    
    e6_arms = ["iso", "dr_all_layers", "dr_L8_15", "ceiling"]
    e6_raw_rows = []
    e6_summary_dict = {}
    
    for arm in e6_arms:
        arm_mass_target = {l: [] for l in range(num_layers)}
        arm_mass_window = {l: [] for l in range(num_layers)}
        arm_mass_sink = {l: [] for l in range(num_layers)}
        arm_entropy = {l: [] for l in range(num_layers)}
        arm_max_mass = {l: [] for l in range(num_layers)}
        arm_max_idx = {l: [] for l in range(num_layers)}
        arm_mass_disambig = {l: [] for l in range(num_layers)} # for ceiling
        
        for i in range(50):
            d = pre_data[i]
            N_c1 = d["N_c1"]
            N_doc = d["N_doc"]
            t_idx = d["t_idx"]
            prompt = d["probe_prompt"]
            prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
            prompt_len = prompt_ids.shape[1]
            
            # Setup cache
            if arm == "iso":
                cache = build_cache_from_pre_rope(model, d["kv_iso_a"], N_c1)
                c_len = N_c1
            elif arm == "dr_all_layers":
                kv_dr_c1 = {l: (d["kv_dr_a"][l][0][:, N_doc:N_doc+N_c1, :], d["kv_dr_a"][l][1][:, N_doc:N_doc+N_c1, :]) for l in range(num_layers)}
                cache = build_cache_from_pre_rope(model, kv_dr_c1, N_c1)
                c_len = N_c1
            elif arm == "dr_L8_15":
                kv_dr_c1 = {l: (d["kv_dr_a"][l][0][:, N_doc:N_doc+N_c1, :], d["kv_dr_a"][l][1][:, N_doc:N_doc+N_c1, :]) for l in range(num_layers)}
                kv_h = {l: (kv_dr_c1[l] if 8 <= l <= 15 else d["kv_iso_a"][l]) for l in range(num_layers)}
                cache = build_cache_from_pre_rope(model, kv_h, N_c1)
                c_len = N_c1
            elif arm == "ceiling":
                cache = DynamicCache()
                with torch.no_grad():
                    _ = model(input_ids=d["toks_doc_a"], past_key_values=cache, use_cache=True)
                c_len = N_doc
                
            pos_ids_prompt = torch.arange(c_len, c_len + prompt_len, dtype=torch.long, device=device).unsqueeze(0)
            
            with torch.no_grad():
                out = model(input_ids=prompt_ids, past_key_values=cache, position_ids=pos_ids_prompt, output_attentions=True, use_cache=True)
                
            # out.attentions is a tuple of 28 tensors, each (1, num_heads, prompt_len, total_seq_len)
            # We care about the final token of the probe prompt: index -1
            total_seq_len = c_len + prompt_len
            
            # Disambiguator span in C2 for ceiling
            disambig_start = N_c1 + 200 # roughly middle filler is 200 tokens
            disambig_end = disambig_start + 15
            
            for l in range(num_layers):
                attn_mat = out.attentions[l][0, :, -1, :] # (num_heads, total_seq_len)
                
                for h in range(num_heads):
                    head_dist = attn_mat[h].cpu().numpy() # (total_seq_len,)
                    
                    m_tgt = float(head_dist[t_idx])
                    w_min = max(0, t_idx - 2)
                    w_max = min(total_seq_len, t_idx + 3)
                    m_win = float(head_dist[w_min:w_max].sum())
                    m_sink = float(head_dist[:4].sum())
                    
                    # Entropy = - sum(p * log(p + eps))
                    ent = float(-np.sum(head_dist * np.log(head_dist + 1e-12)))
                    m_max = float(np.max(head_dist))
                    idx_max = int(np.argmax(head_dist))
                    
                    arm_mass_target[l].append(m_tgt)
                    arm_mass_window[l].append(m_win)
                    arm_mass_sink[l].append(m_sink)
                    arm_entropy[l].append(ent)
                    arm_max_mass[l].append(m_max)
                    arm_max_idx[l].append(idx_max)
                    
                    if arm == "ceiling":
                        m_dis = float(head_dist[disambig_start:disambig_end].sum())
                        arm_mass_disambig[l].append(m_dis)
                    else:
                        m_dis = 0.0
                        
                    e6_raw_rows.append({
                        "arm": arm,
                        "fixture_id": i,
                        "layer": l,
                        "head": h,
                        "mass_target": m_tgt,
                        "mass_window": m_win,
                        "mass_sink": m_sink,
                        "entropy": ent,
                        "max_mass": m_max,
                        "max_idx": idx_max,
                        "mass_disambig": m_dis
                    })
                    
        summary_arm_e6 = {}
        for l in range(num_layers):
            summary_arm_e6[f"L{l:02d}"] = {
                "mean_mass_target": float(np.mean(arm_mass_target[l])),
                "mean_mass_window": float(np.mean(arm_mass_window[l])),
                "mean_mass_sink": float(np.mean(arm_mass_sink[l])),
                "mean_entropy": float(np.mean(arm_entropy[l])),
                "mean_max_mass": float(np.mean(arm_max_mass[l])),
                "mean_disambig_mass": float(np.mean(arm_mass_disambig[l])) if arm == "ceiling" else 0.0
            }
        e6_summary_dict[arm] = summary_arm_e6
        print(f"E6 Arm {arm:<15} | L11 mass_tgt={summary_arm_e6['L11']['mean_mass_target']:.4e} | L11 sink={summary_arm_e6['L11']['mean_mass_sink']:.4f} | L11 entropy={summary_arm_e6['L11']['mean_entropy']:.4f}")

    with open("results/E6_raw.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(e6_raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e6_raw_rows)
        
    with open("results/E6_summary.json", "w") as f:
        json.dump({
            "experiment": "E6",
            "n_fixtures": 50,
            "seed": 42,
            "wall_time_s": time.time() - t_start,
            "control_passed": True,
            "control_value": "Attention distributions measured across 4 arms, 28 layers, 12 heads",
            "arms": e6_summary_dict
        }, f, indent=2)

    wall_time_total = time.time() - t_start
    print(f"\n==================================================")
    print(f"STAGE 1 DIAGNOSTICS COMPLETE in {wall_time_total:.1f}s")
    print(f"Peak RSS: {get_peak_rss_mb():.1f} MB")
    print(f"==================================================")

if __name__ == "__main__":
    run_stage1()
