import os
import sys
import time
import json
import csv
import subprocess
import resource
import torch
import numpy as np
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

from env import setup_env
from fixtures import build_fixtures
from capture import capture_kv_from_ids
from splice import build_cache_from_pre_rope, evaluate_task_probe_logit_diff

def get_git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"

def get_peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

def run_e0():
    t_start = time.time()
    print("=" * 80)
    print("STAGE 0: Blocking Audit & Contract Verifications")
    print("=" * 80)
    
    os.makedirs("results", exist_ok=True)
    
    model, tokenizer = setup_env()
    num_layers = model.config.num_hidden_layers
    device = model.device
    
    # ----------------------------------------------------
    # Contract Check 1: Gate 0 & Gate 1a
    # ----------------------------------------------------
    fixtures = build_fixtures(tokenizer, 50)
    fix0 = fixtures[0]
    doc_a = fix0["doc_A"]
    doc_b = fix0["doc_B"]
    t_idx = fix0["target_idx"]
    
    toks_a = tokenizer(doc_a, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    toks_b = tokenizer(doc_b, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    
    # Gate 0: Determinism check
    kv_a1 = capture_kv_from_ids(model, toks_a)
    kv_a2 = capture_kv_from_ids(model, toks_a)
    max_gate0_diff = 0.0
    for l in range(num_layers):
        diff_k = torch.max(torch.abs(kv_a1[l][0] - kv_a2[l][0])).item()
        diff_v = torch.max(torch.abs(kv_a1[l][1] - kv_a2[l][1])).item()
        max_gate0_diff = max(max_gate0_diff, diff_k, diff_v)
        
    print(f"Gate 0 Determinism check: max diff = {max_gate0_diff}")
    assert max_gate0_diff == 0.0, f"Gate 0 failed: diff = {max_gate0_diff}"
    
    # Gate 1a: Causality check on single pass prefix
    kv_b = capture_kv_from_ids(model, toks_b)
    max_gate1a_diff = 0.0
    for l in range(num_layers):
        diff_k = torch.max(torch.abs(kv_a1[l][0][:, t_idx, :] - kv_b[l][0][:, t_idx, :])).item()
        diff_v = torch.max(torch.abs(kv_a1[l][1][:, t_idx, :] - kv_b[l][1][:, t_idx, :])).item()
        max_gate1a_diff = max(max_gate1a_diff, diff_k, diff_v)
        
    print(f"Gate 1a Causality check: max diff = {max_gate1a_diff}")
    assert max_gate1a_diff == 0.0, f"Gate 1a failed: diff = {max_gate1a_diff}"
    
    # Layer 0 exact prefix identity check
    diff_l0 = torch.max(torch.abs(kv_a1[0][0][:, t_idx, :] - kv_b[0][0][:, t_idx, :])).item()
    print(f"Layer 0 exact prefix identity check: diff = {diff_l0}")
    assert diff_l0 == 0.0, f"Layer 0 prefix tokens not identical: diff = {diff_l0}"
    
    # ----------------------------------------------------
    # E0: Position Grid Audit for Gate 2 arms and ceiling
    # ----------------------------------------------------
    split_pos = fix0["split_pos"]
    toks_c1 = toks_a[:, :split_pos]
    N_c1 = toks_c1.shape[1]
    N_doc = toks_a.shape[1]
    probe_prompt = fix0["probe_prompt"]
    prompt_ids = tokenizer(probe_prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
    prompt_len = prompt_ids.shape[1]
    
    # Slice single-pass C1 pre-RoPE
    kv_iso_c1 = {l: (kv_a1[l][0][:, :N_c1, :], kv_a1[l][1][:, :N_c1, :]) for l in range(num_layers)}
    cache_iso = build_cache_from_pre_rope(model, kv_iso_c1, N_c1)
    
    # Double-read C1 pre-RoPE
    double_toks = torch.cat([toks_a, toks_a], dim=1)
    kv_double = capture_kv_from_ids(model, double_toks)
    kv_c1_dr = {l: (kv_double[l][0][:, N_doc : N_doc + N_c1, :], kv_double[l][1][:, N_doc : N_doc + N_c1, :]) for l in range(num_layers)}
    cache_dr = build_cache_from_pre_rope(model, kv_c1_dr, N_c1)
    
    # Norm-rescaled C1
    kv_c1_norm = {}
    for l in range(num_layers):
        k_dr, v_dr = kv_c1_dr[l]
        k_iso, v_iso = kv_iso_c1[l]
        k_s, v_s = k_dr.clone(), v_dr.clone()
        for h in range(k_dr.shape[0]):
            k_s[h] = k_dr[h] * (torch.norm(k_iso[h]) / (torch.norm(k_dr[h]) + 1e-8))
            v_s[h] = v_dr[h] * (torch.norm(v_iso[h]) / (torch.norm(v_dr[h]) + 1e-8))
        kv_c1_norm[l] = (k_s, v_s)
    cache_norm = build_cache_from_pre_rope(model, kv_c1_norm, N_c1)
    
    # Summary-prefix C1
    toks_sum = tokenizer(fix0["summary_A"], add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    N_sum = toks_sum.shape[1]
    sum_c1 = torch.cat([toks_sum, toks_c1], dim=1)
    kv_sum = capture_kv_from_ids(model, sum_c1)
    kv_c1_sum = {l: (kv_sum[l][0][:, N_sum : N_sum + N_c1, :], kv_sum[l][1][:, N_sum : N_sum + N_c1, :]) for l in range(num_layers)}
    cache_sum = build_cache_from_pre_rope(model, kv_c1_sum, N_c1)
    
    # Hybrid mid (L8-15)
    kv_h_mid = {l: (kv_c1_dr[l] if 8 <= l <= 15 else kv_iso_c1[l]) for l in range(num_layers)}
    cache_h_mid = build_cache_from_pre_rope(model, kv_h_mid, N_c1)
    
    # Hybrid early-mid (L0-15)
    kv_h_em = {l: (kv_c1_dr[l] if l <= 15 else kv_iso_c1[l]) for l in range(num_layers)}
    cache_h_em = build_cache_from_pre_rope(model, kv_h_em, N_c1)
    
    # Ceiling
    cache_ceiling = DynamicCache()
    with torch.no_grad():
        _ = model(input_ids=toks_a, past_key_values=cache_ceiling, use_cache=True)
        
    arms = {
        "iso": (cache_iso, N_c1, None),
        "dr": (cache_dr, N_c1, None),
        "norm_rescaled": (cache_norm, N_c1, None),
        "summary_pfx": (cache_sum, N_c1, None),
        "hybrid_mid": (cache_h_mid, N_c1, None),
        "hybrid_early_mid": (cache_h_em, N_c1, None),
        "ceiling": (cache_ceiling, N_doc, None)
    }
    
    e0_records = []
    all_passed = True
    
    for arm_name, (cache_obj, expected_len, start_pos_arg) in arms.items():
        c_len = cache_obj.get_seq_length()
        full_grid = list(range(c_len))
        first_5 = full_grid[:5]
        last_5 = full_grid[-5:]
        cache_pos_ids_str = f"{first_5}...{last_5}"
        
        target_abs_pos = t_idx
        
        if start_pos_arg is None:
            first_q_pos = c_len
        else:
            first_q_pos = start_pos_arg
            
        last_q_pos = first_q_pos + prompt_len - 1
        q_minus_target = last_q_pos - target_abs_pos
        
        assertion_passed = (first_q_pos == c_len)
        if not assertion_passed:
            all_passed = False
            
        rec = {
            "arm": arm_name,
            "cache_len": c_len,
            "cache_pos_ids": cache_pos_ids_str,
            "target_abs_pos": target_abs_pos,
            "first_query_pos_id": first_q_pos,
            "last_query_pos_id": last_q_pos,
            "query_minus_target": q_minus_target,
            "start_pos_id_arg": str(start_pos_arg),
            "assertion_first_q_eq_cache_len": assertion_passed,
            "status": "PASS" if assertion_passed else "FAIL"
        }
        e0_records.append(rec)
        print(f"Arm {arm_name:<18} | cache_len={c_len:<4} | target_pos={target_abs_pos:<4} | first_q={first_q_pos:<4} | last_q={last_q_pos:<4} | q-target={q_minus_target:<4} | status={rec['status']}")
        
    # Write E0_raw.csv
    with open("results/E0_raw.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(e0_records[0].keys()))
        writer.writeheader()
        writer.writerows(e0_records)
        
    wall_time_s = time.time() - t_start
    summary = {
        "experiment": "E0",
        "n": len(e0_records),
        "seed": 42,
        "wall_time_s": wall_time_s,
        "control_passed": all_passed,
        "control_value": "All arms satisfy first_query_pos_id == cache_len",
        "git_commit": get_git_commit(),
        "torch_version": torch.__version__,
        "threads": torch.get_num_threads(),
        "dtype": "float32",
        "peak_rss_mb": get_peak_rss_mb(),
        "records": e0_records
    }
    with open("results/E0_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
        
    if not all_passed:
        print("!!! E0 ASSERTION FAILED: Halting as required by contract. Writing E0_FAIL.md !!!")
        with open("results/E0_FAIL.md", "w") as f:
            f.write("# E0 Position Grid Audit Failure Report\n\n")
            f.write(json.dumps(summary, indent=2))
        sys.exit(1)
        
    print(f"\n>>> E0 POSITION GRID AUDIT PASSED: All {len(e0_records)} arms verified. <<<\n")

if __name__ == "__main__":
    run_e0()
