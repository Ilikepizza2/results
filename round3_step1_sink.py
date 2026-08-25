import os
import sys
import time
import json
import csv
import subprocess
import resource
import math
import numpy as np
import scipy.stats as stats
import torch
import torch.nn.functional as F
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

def run_e12():
    t_start = time.time()
    print("=" * 80, flush=True)
    print("ROUND 3 - STEP 1: E12 Sink Restoration & Attention Audit", flush=True)
    print("=" * 80, flush=True)
    
    os.makedirs("results", exist_ok=True)
    
    model, tokenizer = setup_env()
    for p in model.parameters():
        p.requires_grad = False
    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads
    device = model.device
    
    print("Building 50 minimal pairs across 10 contrast families...", flush=True)
    fixtures = build_fixtures(tokenizer, 50)
    
    tok_A_id = tokenizer("A", add_special_tokens=False)["input_ids"][0]
    tok_B_id = tokenizer("B", add_special_tokens=False)["input_ids"][0]
    
    cont_text = " Historical curators examine and document this cataloged item in museum archives."
    cont_toks = tokenizer(cont_text, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :25].to(device)
    
    # Pre-capture states for all 50 fixtures
    print("Pre-capturing single-pass, double-read, and full prefill states for 50 fixtures...", flush=True)
    pre_data = []
    for i in range(50):
        fix = fixtures[i]
        doc_a = fix["doc_A"]
        doc_b = fix["doc_B"]
        split_pos = fix["split_pos"]
        t_idx = fix["target_idx"]
        prompt = fix["probe_prompt"]
        
        toks_a = tokenizer(doc_a, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        toks_b = tokenizer(doc_b, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        N_doc = toks_a.shape[1]
        
        toks_c1_a = toks_a[:, :split_pos]
        toks_c1_b = toks_b[:, :split_pos]
        N_c1 = toks_c1_a.shape[1]
        
        kv_iso_a = capture_kv_from_ids(model, toks_c1_a)
        kv_iso_b = capture_kv_from_ids(model, toks_c1_b)
        
        double_a = torch.cat([toks_a, toks_a], dim=1)
        double_b = torch.cat([toks_b, toks_b], dim=1)
        kv_dr_a = capture_kv_from_ids(model, double_a)
        kv_dr_b = capture_kv_from_ids(model, double_b)
        
        kv_full_a = capture_kv_from_ids(model, toks_a)
        kv_full_b = capture_kv_from_ids(model, toks_b)
        
        # Precompute reference distribution for Doc A continuation
        cache_full_a = build_cache_from_pre_rope(model, kv_full_a, N_doc)
        p_ref, log_p_ref = compute_ref_logits(model, cache_full_a, cont_toks, N_doc)
        
        # Precompute isolated Doc A reference for drift KL vs isolated C1
        cache_iso_a = build_cache_from_pre_rope(model, kv_iso_a, N_c1)
        p_ref_iso, log_p_ref_iso = compute_ref_logits(model, cache_iso_a, cont_toks, N_c1)
        
        pre_data.append({
            "id": i,
            "fix": fix,
            "N_c1": N_c1,
            "N_doc": N_doc,
            "t_idx": t_idx,
            "prompt": prompt,
            "p_ref_full": p_ref,
            "log_p_ref_full": log_p_ref,
            "p_ref_iso": p_ref_iso,
            "log_p_ref_iso": log_p_ref_iso,
            "kv_iso_a": kv_iso_a,
            "kv_iso_b": kv_iso_b,
            "kv_dr_a": kv_dr_a,
            "kv_dr_b": kv_dr_b,
            "kv_full_a": kv_full_a,
            "kv_full_b": kv_full_b
        })
        if (i + 1) % 10 == 0:
            print(f"  Pre-captured {i+1}/50 fixtures", flush=True)

    # Ceiling S_i
    S_ceil_list = []
    for i in range(50):
        d = pre_data[i]
        c_a = build_cache_from_pre_rope(model, d["kv_full_a"], d["N_doc"])
        c_b = build_cache_from_pre_rope(model, d["kv_full_b"], d["N_doc"])
        _, _, diff_a = evaluate_task_probe_logit_diff(model, tokenizer, c_a, d["prompt"], tok_A_id, tok_B_id)
        _, _, diff_b = evaluate_task_probe_logit_diff(model, tokenizer, c_b, d["prompt"], tok_A_id, tok_B_id)
        S_ceil_list.append(diff_a - diff_b)
    mean_S_ceiling = float(np.mean(S_ceil_list))
    print(f"\nCeiling S_i: {mean_S_ceiling:+.4f}", flush=True)

    # Arm definitions
    # Layer sets: "all_layers" (0..27), "L8_15" (8..15)
    # Sink sizes: dr_nosink (S=0), dr_sink1 (S=1), dr_sink2 (S=2), dr_sink4 (S=4), dr_sink8 (S=8), dr_sink4_control (S=4 from DR itself)
    # Plus reference arms: iso, ceiling
    sink_configs = [
        ("dr_nosink", 0, "iso_sink"),
        ("dr_sink1", 1, "iso_sink"),
        ("dr_sink2", 2, "iso_sink"),
        ("dr_sink4", 4, "iso_sink"),
        ("dr_sink8", 8, "iso_sink"),
        ("dr_sink4_control", 4, "dr_sink_noop")
    ]
    
    layer_groups = [("all_layers", list(range(num_layers))), ("L8_15", list(range(8, 16)))]
    
    e12_arms = []
    for lg_name, lg_layers in layer_groups:
        for sc_name, sink_len, sink_source in sink_configs:
            e12_arms.append((f"{sc_name}_{lg_name}", sc_name, sink_len, sink_source, lg_name, lg_layers))
            
    e12_arms.append(("iso", "iso", 0, "iso", "all", list(range(num_layers))))
    e12_arms.append(("ceiling", "ceiling", 0, "full", "all", list(range(num_layers))))

    e12_raw_rows = []
    e12_attn_rows = []
    e12_summary = {}

    for arm_id, sc_name, sink_len, sink_source, lg_name, lg_layers in e12_arms:
        S_list = []
        drift_kl_full_list = []
        drift_kl_iso_list = []
        
        # Attention metric accumulators across 50 fixtures
        attn_mass_target = {l: [] for l in range(num_layers)}
        attn_mass_window = {l: [] for l in range(num_layers)}
        attn_mass_sink = {l: [] for l in range(num_layers)}
        attn_entropy = {l: [] for l in range(num_layers)}
        attn_max_mass = {l: [] for l in range(num_layers)}
        attn_max_idx = {l: [] for l in range(num_layers)}
        
        for i in range(50):
            d = pre_data[i]
            N_c1 = d["N_c1"]
            N_doc = d["N_doc"]
            t_idx = d["t_idx"]
            prompt = d["prompt"]
            prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
            prompt_len = prompt_ids.shape[1]
            
            def build_e12_cache(v_char):
                if sc_name == "iso":
                    kv_iso = d["kv_iso_a"] if v_char == "A" else d["kv_iso_b"]
                    return build_cache_from_pre_rope(model, kv_iso, N_c1)
                elif sc_name == "ceiling":
                    kv_full = d["kv_full_a"] if v_char == "A" else d["kv_full_b"]
                    return build_cache_from_pre_rope(model, kv_full, N_doc)
                    
                kv_iso = d["kv_iso_a"] if v_char == "A" else d["kv_iso_b"]
                kv_dr = d["kv_dr_a"] if v_char == "A" else d["kv_dr_b"]
                
                kv_assembled = {}
                for l in range(num_layers):
                    k_iso, v_iso = kv_iso[l][0][:, :N_c1, :], kv_iso[l][1][:, :N_c1, :]
                    k_dr, v_dr = kv_dr[l][0][:, N_doc:N_doc+N_c1, :], kv_dr[l][1][:, N_doc:N_doc+N_c1, :]
                    
                    if l in lg_layers:
                        if sink_len == 0:
                            k_use, v_use = k_dr.clone(), v_dr.clone()
                        elif sink_source == "iso_sink":
                            # Prepend isolated sink tokens at 0..sink_len-1
                            k_use = torch.cat([k_iso[:, :sink_len, :], k_dr[:, sink_len:N_c1, :]], dim=1)
                            v_use = torch.cat([v_iso[:, :sink_len, :], v_dr[:, sink_len:N_c1, :]], dim=1)
                        elif sink_source == "dr_sink_noop":
                            # No-op control: drawn from DR itself
                            k_use = k_dr.clone()
                            v_use = v_dr.clone()
                    else:
                        k_use, v_use = k_iso.clone(), v_iso.clone()
                        
                    kv_assembled[l] = (k_use, v_use)
                return build_cache_from_pre_rope(model, kv_assembled, N_c1)

            cache_a = build_e12_cache("A")
            cache_b = build_e12_cache("B")
            
            _, _, diff_a = evaluate_task_probe_logit_diff(model, tokenizer, cache_a, prompt, tok_A_id, tok_B_id)
            _, _, diff_b = evaluate_task_probe_logit_diff(model, tokenizer, cache_b, prompt, tok_A_id, tok_B_id)
            S_i = diff_a - diff_b
            S_list.append(S_i)
            
            c_len = N_doc if sc_name == "ceiling" else N_c1
            
            # Drift KL vs full ceiling
            dkl_full = compute_candidate_kl_from_ref(model, d["p_ref_full"], d["log_p_ref_full"], cache_a, cont_toks, c_len)
            drift_kl_full_list.append(dkl_full)
            
            # Drift KL vs isolated C1
            dkl_iso = compute_candidate_kl_from_ref(model, d["p_ref_iso"], d["log_p_ref_iso"], cache_a, cont_toks, c_len)
            drift_kl_iso_list.append(dkl_iso)
            
            # Attention panel on Doc A
            pos_ids_prompt = torch.arange(c_len, c_len + prompt_len, dtype=torch.long, device=device).unsqueeze(0)
            temp_cache_attn = DynamicCache()
            for l in range(num_layers):
                temp_cache_attn.update(cache_a.layers[l].keys.clone(), cache_a.layers[l].values.clone(), l)
            with torch.no_grad():
                out_attn = model(input_ids=prompt_ids, past_key_values=temp_cache_attn, position_ids=pos_ids_prompt, output_attentions=True, use_cache=True)
                
            total_seq_len = c_len + prompt_len
            for l in range(num_layers):
                attn_mat = out_attn.attentions[l][0, :, -1, :] # (num_heads, total_seq_len)
                for h in range(num_heads):
                    head_dist = attn_mat[h].cpu().numpy()
                    m_tgt = float(head_dist[t_idx])
                    w_min = max(0, t_idx - 2)
                    w_max = min(total_seq_len, t_idx + 3)
                    m_win = float(head_dist[w_min:w_max].sum())
                    m_sink = float(head_dist[:4].sum())
                    ent = float(-np.sum(head_dist * np.log(head_dist + 1e-12)))
                    m_max = float(np.max(head_dist))
                    idx_max = int(np.argmax(head_dist))
                    
                    attn_mass_target[l].append(m_tgt)
                    attn_mass_window[l].append(m_win)
                    attn_mass_sink[l].append(m_sink)
                    attn_entropy[l].append(ent)
                    attn_max_mass[l].append(m_max)
                    attn_max_idx[l].append(idx_max)
                    
                    if i < 5: # log subset of raw head records
                        e12_attn_rows.append({
                            "arm": arm_id,
                            "fixture_id": i,
                            "layer": l,
                            "head": h,
                            "mass_target": m_tgt,
                            "mass_window": m_win,
                            "mass_sink": m_sink,
                            "entropy": ent,
                            "max_mass": m_max,
                            "max_idx": idx_max
                        })
                        
            e12_raw_rows.append({
                "arm": arm_id,
                "fixture_id": i,
                "S_i": S_i,
                "diff_A": diff_a,
                "diff_B": diff_b,
                "drift_kl_full": dkl_full,
                "drift_kl_iso": dkl_iso
            })
            
        S_arr = np.array(S_list)
        ci_S = bootstrap_ci(S_arr, 10000)
        mean_S = float(np.mean(S_arr))
        pct_ceil = (mean_S / mean_S_ceiling) * 100.0 if mean_S_ceiling != 0 else 0.0
        
        layer_attn_summary = {}
        for l in range(num_layers):
            layer_attn_summary[f"L{l:02d}"] = {
                "mean_mass_target": float(np.mean(attn_mass_target[l])),
                "mean_mass_window": float(np.mean(attn_mass_window[l])),
                "mean_mass_sink": float(np.mean(attn_mass_sink[l])),
                "mean_entropy": float(np.mean(attn_entropy[l])),
                "mean_max_mass": float(np.mean(attn_max_mass[l]))
            }
            
        sink_mass_l04 = layer_attn_summary["L04"]["mean_mass_sink"]
        
        e12_summary[arm_id] = {
            "mean_S_i": mean_S,
            "ci_95": [float(ci_S[0]), float(ci_S[1])],
            "pct_of_ceiling": pct_ceil,
            "mean_drift_kl_full": float(np.mean(drift_kl_full_list)),
            "mean_drift_kl_iso": float(np.mean(drift_kl_iso_list)),
            "sink_mass_L04": sink_mass_l04,
            "attention_panel": layer_attn_summary
        }
        
        print(f"E12 Arm {arm_id:<28} | S_i = {mean_S:+7.4f} [{ci_S[0]:+6.4f}, {ci_S[1]:+6.4f}] | %Ceil = {pct_ceil:+6.2f}% | KL_full = {np.mean(drift_kl_full_list):.5f} | L04 Sink = {sink_mass_l04:.4f}", flush=True)

    # Verification of controls
    dr_nosink_all_mean = e12_summary["dr_nosink_all_layers"]["mean_S_i"]
    dr_nosink_replicated = (-0.0485 <= dr_nosink_all_mean <= 0.0587)
    
    dr_sink4_control_mean = e12_summary["dr_sink4_control_all_layers"]["mean_S_i"]
    control_identical = abs(dr_sink4_control_mean - dr_nosink_all_mean) < 1e-5
    
    stop_rule_l04_passed = e12_summary["dr_sink4_all_layers"]["sink_mass_L04"] >= 0.30
    
    print(f"\nReplication check (dr_nosink in CI): {dr_nosink_replicated}", flush=True)
    print(f"Control check (dr_sink4_control == dr_nosink): {control_identical}", flush=True)
    print(f"Stop-rule check (dr_sink4 L04 sink mass >= 0.30): {stop_rule_l04_passed} (value = {e12_summary['dr_sink4_all_layers']['sink_mass_L04']:.4f})", flush=True)

    # Write E12 artifacts
    with open("results/E12_raw.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(e12_raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e12_raw_rows)
        
    with open("results/E12_attn_heads.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(e12_attn_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e12_attn_rows)
        
    with open("results/E12_summary.json", "w") as f:
        json.dump({
            "experiment": "E12",
            "seed": 42,
            "wall_time_s": time.time() - t_start,
            "control_passed": dr_nosink_replicated and control_identical,
            "control_value": f"dr_nosink={dr_nosink_all_mean:+.4f}, dr_sink4_control={dr_sink4_control_mean:+.4f}",
            "stop_rule_l04_passed": stop_rule_l04_passed,
            "ceiling_S_i": mean_S_ceiling,
            "arms": e12_summary
        }, f, indent=2)

    wall_time_total = time.time() - t_start
    print(f"\n==================================================", flush=True)
    print(f"E12 SINK RESTORATION COMPLETE in {wall_time_total:.1f}s", flush=True)
    print(f"Peak RSS: {get_peak_rss_mb():.1f} MB", flush=True)
    print(f"==================================================", flush=True)

if __name__ == "__main__":
    run_e12()
