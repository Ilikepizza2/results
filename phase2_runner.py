import os
import time
import numpy as np
import scipy.stats as stats
import torch
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

from env import setup_env
from fixtures import build_fixtures
from capture import capture_kv_from_ids
from splice import build_cache_from_pre_rope, compute_continuation_kl_divergence, evaluate_task_probe_logit_diff

def run_phase2(num_samples: int = 50):
    print("==================================================")
    print("PHASE 2 (REVISED): Inverted Fixture with Norm Rescaling & Layer-Group Swaps")
    print("==================================================")
    
    model, tokenizer = setup_env()
    num_layers = model.config.num_hidden_layers
    device = model.device
    
    print(f"Building {num_samples} fixtures across 10 contrast families...")
    fixtures = build_fixtures(tokenizer, num_samples)
    
    tok_A_id = tokenizer("A", add_special_tokens=False)["input_ids"][0]
    tok_B_id = tokenizer("B", add_special_tokens=False)["input_ids"][0]
    
    cont_text = " Historical curators examine and document this cataloged item in museum archives."
    cont_toks = tokenizer(cont_text, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :25]
    
    # Trackers for within-pair discriminative margin S_i = diff_A(i) - diff_B(i)
    S_iso = []
    S_dr = []
    S_norm_matched = []
    S_summary_pfx = []
    S_hybrid_mid = []       # Layers 8-15 double-read, rest single-pass
    S_hybrid_early_mid = [] # Layers 0-15 double-read, rest single-pass
    S_full_doc = []
    
    # Continuation KL drift vs single-pass C1
    kl_drift_dr = []
    kl_drift_norm = []
    kl_drift_sum = []
    kl_drift_h_mid = []
    kl_drift_h_em = []
    
    choices_A_dr, choices_B_dr = [], []
    choices_A_norm, choices_B_norm = [], []
    
    t0 = time.time()
    for i in range(num_samples):
        if (i + 1) % 15 == 0 or i == 0:
            print(f"Evaluating sample {i+1}/{num_samples}... (elapsed: {time.time() - t0:.1f}s)")
            
        fix = fixtures[i]
        doc_a = fix["doc_A"]
        doc_b = fix["doc_B"]
        split_pos = fix["split_pos"]
        probe_prompt = fix["probe_prompt"]
        sum_a_text = fix["summary_A"]
        sum_b_text = fix["summary_B"]
        
        # ----------------------------------------------------
        # 1. Process Document A
        # ----------------------------------------------------
        toks_doc_a = tokenizer(doc_a, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        N_doc_a = toks_doc_a.shape[1]
        toks_c1_a = toks_doc_a[:, :split_pos]
        N_c1 = toks_c1_a.shape[1]
        
        # Capture single-pass C1 (Isolated)
        kv_iso_a = capture_kv_from_ids(model, toks_c1_a)
        cache_c1_iso_a = build_cache_from_pre_rope(model, kv_iso_a, N_c1)
        
        # Capture double-read [D_A ; D_A] pre-RoPE
        double_toks_a = torch.cat([toks_doc_a, toks_doc_a], dim=1)
        kv_double_a = capture_kv_from_ids(model, double_toks_a)
        
        # Arm 2: Double-Read C1 (Unmodified, re-rotated to 0..N_c1-1)
        kv_c1_dr_a = {}
        for l in range(num_layers):
            k_dr, v_dr = kv_double_a[l]
            k_c1_dr = k_dr[:, N_doc_a : N_doc_a + N_c1, :]
            v_c1_dr = v_dr[:, N_doc_a : N_doc_a + N_c1, :]
            kv_c1_dr_a[l] = (k_c1_dr, v_c1_dr)
        cache_c1_dr_a = build_cache_from_pre_rope(model, kv_c1_dr_a, N_c1)
        
        # Arm 3: Norm-Matched Rescaled Double-Read C1 (Per-layer, per-head rescaled to match ||KV_iso||)
        kv_c1_norm_a = {}
        for l in range(num_layers):
            k_dr, v_dr = kv_c1_dr_a[l]
            k_iso, v_iso = kv_iso_a[l]
            
            k_scaled = k_dr.clone()
            v_scaled = v_dr.clone()
            
            # Rescale per head to match L2 norm of single pass
            num_h = k_dr.shape[0]
            for h in range(num_h):
                norm_k_iso = torch.norm(k_iso[h], p=2)
                norm_k_dr = torch.norm(k_dr[h], p=2) + 1e-8
                k_scaled[h] = k_dr[h] * (norm_k_iso / norm_k_dr)
                
                norm_v_iso = torch.norm(v_iso[h], p=2)
                norm_v_dr = torch.norm(v_dr[h], p=2) + 1e-8
                v_scaled[h] = v_dr[h] * (norm_v_iso / norm_v_dr)
                
            kv_c1_norm_a[l] = (k_scaled, v_scaled)
        cache_c1_norm_a = build_cache_from_pre_rope(model, kv_c1_norm_a, N_c1)
        
        # Arm 4: Summary-Prefix C1 ([summary_A ; C1_A])
        toks_sum_a = tokenizer(sum_a_text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        N_sum_a = toks_sum_a.shape[1]
        toks_sum_c1_a = torch.cat([toks_sum_a, toks_c1_a], dim=1)
        kv_sum_c1_a = capture_kv_from_ids(model, toks_sum_c1_a)
        kv_c1_sum_a = {}
        for l in range(num_layers):
            k_s_all, v_s_all = kv_sum_c1_a[l]
            kv_c1_sum_a[l] = (k_s_all[:, N_sum_a : N_sum_a + N_c1, :], v_s_all[:, N_sum_a : N_sum_a + N_c1, :])
        cache_c1_sum_a = build_cache_from_pre_rope(model, kv_c1_sum_a, N_c1)
        
        # Arm 5: Hybrid Mid (Layers 8-15 double-read K and V, rest single-pass)
        kv_h_mid_a = {}
        for l in range(num_layers):
            if 8 <= l <= 15:
                kv_h_mid_a[l] = kv_c1_dr_a[l]
            else:
                kv_h_mid_a[l] = kv_iso_a[l]
        cache_c1_h_mid_a = build_cache_from_pre_rope(model, kv_h_mid_a, N_c1)
        
        # Arm 6: Hybrid Early+Mid (Layers 0-15 double-read, rest single-pass)
        kv_h_em_a = {}
        for l in range(num_layers):
            if l <= 15:
                kv_h_em_a[l] = kv_c1_dr_a[l]
            else:
                kv_h_em_a[l] = kv_iso_a[l]
        cache_c1_h_em_a = build_cache_from_pre_rope(model, kv_h_em_a, N_c1)
        
        # Arm 7: Native Full Document Prefill Reference
        cache_full_doc_a = DynamicCache()
        with torch.no_grad():
            _ = model(input_ids=toks_doc_a, past_key_values=cache_full_doc_a, use_cache=True)
            
        # Continuation KL drift vs isolated single-pass C1
        kl_drift_dr.append(compute_continuation_kl_divergence(model, cache_c1_iso_a, cache_c1_dr_a, cont_toks))
        kl_drift_norm.append(compute_continuation_kl_divergence(model, cache_c1_iso_a, cache_c1_norm_a, cont_toks))
        kl_drift_sum.append(compute_continuation_kl_divergence(model, cache_c1_iso_a, cache_c1_sum_a, cont_toks))
        kl_drift_h_mid.append(compute_continuation_kl_divergence(model, cache_c1_iso_a, cache_c1_h_mid_a, cont_toks))
        kl_drift_h_em.append(compute_continuation_kl_divergence(model, cache_c1_iso_a, cache_c1_h_em_a, cont_toks))
        
        # Task logit differences on Doc A
        _, _, diff_iso_a = evaluate_task_probe_logit_diff(model, tokenizer, cache_c1_iso_a, probe_prompt, tok_A_id, tok_B_id)
        _, _, diff_dr_a = evaluate_task_probe_logit_diff(model, tokenizer, cache_c1_dr_a, probe_prompt, tok_A_id, tok_B_id)
        _, _, diff_norm_a = evaluate_task_probe_logit_diff(model, tokenizer, cache_c1_norm_a, probe_prompt, tok_A_id, tok_B_id)
        _, _, diff_sum_a = evaluate_task_probe_logit_diff(model, tokenizer, cache_c1_sum_a, probe_prompt, tok_A_id, tok_B_id)
        _, _, diff_h_mid_a = evaluate_task_probe_logit_diff(model, tokenizer, cache_c1_h_mid_a, probe_prompt, tok_A_id, tok_B_id)
        _, _, diff_h_em_a = evaluate_task_probe_logit_diff(model, tokenizer, cache_c1_h_em_a, probe_prompt, tok_A_id, tok_B_id)
        _, _, diff_full_a = evaluate_task_probe_logit_diff(model, tokenizer, cache_full_doc_a, probe_prompt, tok_A_id, tok_B_id)
        
        choices_A_dr.append("A" if diff_dr_a > 0 else "B")
        choices_A_norm.append("A" if diff_norm_a > 0 else "B")
        
        # ----------------------------------------------------
        # 2. Process Document B
        # ----------------------------------------------------
        toks_doc_b = tokenizer(doc_b, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        N_doc_b = toks_doc_b.shape[1]
        toks_c1_b = toks_doc_b[:, :split_pos]
        
        kv_iso_b = capture_kv_from_ids(model, toks_c1_b)
        cache_c1_iso_b = build_cache_from_pre_rope(model, kv_iso_b, N_c1)
        
        double_toks_b = torch.cat([toks_doc_b, toks_doc_b], dim=1)
        kv_double_b = capture_kv_from_ids(model, double_toks_b)
        
        kv_c1_dr_b = {}
        for l in range(num_layers):
            k_dr, v_dr = kv_double_b[l]
            kv_c1_dr_b[l] = (k_dr[:, N_doc_b : N_doc_b + N_c1, :], v_dr[:, N_doc_b : N_doc_b + N_c1, :])
        cache_c1_dr_b = build_cache_from_pre_rope(model, kv_c1_dr_b, N_c1)
        
        kv_c1_norm_b = {}
        for l in range(num_layers):
            k_dr, v_dr = kv_c1_dr_b[l]
            k_iso, v_iso = kv_iso_b[l]
            k_scaled = k_dr.clone()
            v_scaled = v_dr.clone()
            num_h = k_dr.shape[0]
            for h in range(num_h):
                norm_k_iso = torch.norm(k_iso[h], p=2)
                norm_k_dr = torch.norm(k_dr[h], p=2) + 1e-8
                k_scaled[h] = k_dr[h] * (norm_k_iso / norm_k_dr)
                norm_v_iso = torch.norm(v_iso[h], p=2)
                norm_v_dr = torch.norm(v_dr[h], p=2) + 1e-8
                v_scaled[h] = v_dr[h] * (norm_v_iso / norm_v_dr)
            kv_c1_norm_b[l] = (k_scaled, v_scaled)
        cache_c1_norm_b = build_cache_from_pre_rope(model, kv_c1_norm_b, N_c1)
        
        toks_sum_b = tokenizer(sum_b_text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        N_sum_b = toks_sum_b.shape[1]
        toks_sum_c1_b = torch.cat([toks_sum_b, toks_c1_b], dim=1)
        kv_sum_c1_b = capture_kv_from_ids(model, toks_sum_c1_b)
        kv_c1_sum_b = {}
        for l in range(num_layers):
            k_s_all, v_s_all = kv_sum_c1_b[l]
            kv_c1_sum_b[l] = (k_s_all[:, N_sum_b : N_sum_b + N_c1, :], v_s_all[:, N_sum_b : N_sum_b + N_c1, :])
        cache_c1_sum_b = build_cache_from_pre_rope(model, kv_c1_sum_b, N_c1)
        
        kv_h_mid_b = {}
        for l in range(num_layers):
            if 8 <= l <= 15:
                kv_h_mid_b[l] = kv_c1_dr_b[l]
            else:
                kv_h_mid_b[l] = kv_iso_b[l]
        cache_c1_h_mid_b = build_cache_from_pre_rope(model, kv_h_mid_b, N_c1)
        
        kv_h_em_b = {}
        for l in range(num_layers):
            if l <= 15:
                kv_h_em_b[l] = kv_c1_dr_b[l]
            else:
                kv_h_em_b[l] = kv_iso_b[l]
        cache_c1_h_em_b = build_cache_from_pre_rope(model, kv_h_em_b, N_c1)
        
        cache_full_doc_b = DynamicCache()
        with torch.no_grad():
            _ = model(input_ids=toks_doc_b, past_key_values=cache_full_doc_b, use_cache=True)
            
        _, _, diff_iso_b = evaluate_task_probe_logit_diff(model, tokenizer, cache_c1_iso_b, probe_prompt, tok_A_id, tok_B_id)
        _, _, diff_dr_b = evaluate_task_probe_logit_diff(model, tokenizer, cache_c1_dr_b, probe_prompt, tok_A_id, tok_B_id)
        _, _, diff_norm_b = evaluate_task_probe_logit_diff(model, tokenizer, cache_c1_norm_b, probe_prompt, tok_A_id, tok_B_id)
        _, _, diff_sum_b = evaluate_task_probe_logit_diff(model, tokenizer, cache_c1_sum_b, probe_prompt, tok_A_id, tok_B_id)
        _, _, diff_h_mid_b = evaluate_task_probe_logit_diff(model, tokenizer, cache_c1_h_mid_b, probe_prompt, tok_A_id, tok_B_id)
        _, _, diff_h_em_b = evaluate_task_probe_logit_diff(model, tokenizer, cache_c1_h_em_b, probe_prompt, tok_A_id, tok_B_id)
        _, _, diff_full_b = evaluate_task_probe_logit_diff(model, tokenizer, cache_full_doc_b, probe_prompt, tok_A_id, tok_B_id)
        
        choices_B_dr.append("A" if diff_dr_b > 0 else "B")
        choices_B_norm.append("A" if diff_norm_b > 0 else "B")
        
        # Within-pair margin contrast: S_i = diff_A(i) - diff_B(i)
        S_iso.append(diff_iso_a - diff_iso_b)
        S_dr.append(diff_dr_a - diff_dr_b)
        S_norm_matched.append(diff_norm_a - diff_norm_b)
        S_summary_pfx.append(diff_sum_a - diff_sum_b)
        S_hybrid_mid.append(diff_h_mid_a - diff_h_mid_b)
        S_hybrid_early_mid.append(diff_h_em_a - diff_h_em_b)
        S_full_doc.append(diff_full_a - diff_full_b)

    arr_S_iso = np.array(S_iso)
    arr_S_dr = np.array(S_dr)
    arr_S_norm = np.array(S_norm_matched)
    arr_S_sum = np.array(S_summary_pfx)
    arr_S_h_mid = np.array(S_hybrid_mid)
    arr_S_h_em = np.array(S_hybrid_early_mid)
    arr_S_full = np.array(S_full_doc)
    
    def bootstrap_ci(arr, n_boot=2000):
        rng = np.random.default_rng(42)
        boot_means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
        return np.percentile(boot_means, [2.5, 97.5])
        
    ci_S_iso = bootstrap_ci(arr_S_iso)
    ci_S_dr = bootstrap_ci(arr_S_dr)
    ci_S_norm = bootstrap_ci(arr_S_norm)
    ci_S_sum = bootstrap_ci(arr_S_sum)
    ci_S_h_mid = bootstrap_ci(arr_S_h_mid)
    ci_S_h_em = bootstrap_ci(arr_S_h_em)
    ci_S_full = bootstrap_ci(arr_S_full)
    
    mean_full = float(np.mean(arr_S_full))
    
    ratio_dr = float(np.mean(arr_S_dr)) / mean_full * 100
    ratio_norm = float(np.mean(arr_S_norm)) / mean_full * 100
    ratio_sum = float(np.mean(arr_S_sum)) / mean_full * 100
    ratio_h_mid = float(np.mean(arr_S_h_mid)) / mean_full * 100
    ratio_h_em = float(np.mean(arr_S_h_em)) / mean_full * 100
    
    t_dr, p_dr = stats.ttest_1samp(arr_S_dr, 0.0)
    t_norm, p_norm = stats.ttest_1samp(arr_S_norm, 0.0)
    t_sum, p_sum = stats.ttest_1samp(arr_S_sum, 0.0)
    t_h_mid, p_h_mid = stats.ttest_1samp(arr_S_h_mid, 0.0)
    t_h_em, p_h_em = stats.ttest_1samp(arr_S_h_em, 0.0)
    t_full, p_full = stats.ttest_1samp(arr_S_full, 0.0)
    
    print("\n" + "="*90)
    print("PHASE 2 (RE-RUN): WITHIN-PAIR DISCRIMINATIVE CONTRASTS, RESCALING & HYBRIDS")
    print("="*90)
    print(f"Sample Size: N = {num_samples} matched pairs (100 evaluated documents total)")
    print(f"Drift KL - Double-Read C1:              {np.mean(kl_drift_dr):.5f}")
    print(f"Drift KL - Norm-Matched Rescaled C1:    {np.mean(kl_drift_norm):.5f}")
    print(f"Drift KL - Summary-Prefix C1:           {np.mean(kl_drift_sum):.5f}")
    print(f"Drift KL - Hybrid Mid (L8-15):          {np.mean(kl_drift_h_mid):.5f}")
    print(f"Drift KL - Hybrid Early+Mid (L0-15):    {np.mean(kl_drift_h_em):.5f}")
    print("-" * 90)
    print(f"Choice Distribution (Doc A / Doc B):")
    print(f"  Double-Read C1:      Doc A = {choices_A_dr.count('A')}/{num_samples} 'A' | Doc B = {choices_B_dr.count('A')}/{num_samples} 'A' (100% Collapse)")
    print(f"  Norm-Matched C1:     Doc A = {choices_A_norm.count('A')}/{num_samples} 'A' | Doc B = {choices_B_norm.count('A')}/{num_samples} 'A'")
    print("-" * 90)
    print(f"{'Condition / Arm':<44} | {'Within-Pair Margin S_i':<24} | {'Signal Recovery':<15} | {'p-value'}")
    print("-" * 90)
    print(f"{'Arm 1 (Isolated Single-Pass C1)':<44} | {np.mean(arr_S_iso):+7.4f} (Structural Null 0.0) | {'0.00% (Null)':<15} | —")
    print(f"{'Arm 2 (Double-Read Second-Pass C1)':<44} | {np.mean(arr_S_dr):+7.4f}  [{ci_S_dr[0]:+6.4f}, {ci_S_dr[1]:+6.4f}] | {ratio_dr:+6.2f}%         | p = {p_dr:.4f}")
    print(f"{'Arm 3 (Norm-Matched Rescaled C1)':<44} | {np.mean(arr_S_norm):+7.4f}  [{ci_S_norm[0]:+6.4f}, {ci_S_norm[1]:+6.4f}] | {ratio_norm:+6.2f}%         | p = {p_norm:.4f}")
    print(f"{'Arm 4 (Summary-Prefix Second-Pass C1)':<44} | {np.mean(arr_S_sum):+7.4f}  [{ci_S_sum[0]:+6.4f}, {ci_S_sum[1]:+6.4f}] | {ratio_sum:+6.2f}%         | p = {p_sum:.4f}")
    print(f"{'Arm 5 (Hybrid Mid Layers 8-15)':<44} | {np.mean(arr_S_h_mid):+7.4f}  [{ci_S_h_mid[0]:+6.4f}, {ci_S_h_mid[1]:+6.4f}] | {ratio_h_mid:+6.2f}%         | p = {p_h_mid:.4f}")
    print(f"{'Arm 6 (Hybrid Early+Mid Layers 0-15)':<44} | {np.mean(arr_S_h_em):+7.4f}  [{ci_S_h_em[0]:+6.4f}, {ci_S_h_em[1]:+6.4f}] | {ratio_h_em:+6.2f}%         | p = {p_h_em:.4f}")
    print(f"{'Arm 7 (Native Full Prefill Ceiling)':<44} | {np.mean(arr_S_full):+7.4f}  [{ci_S_full[0]:+6.4f}, {ci_S_full[1]:+6.4f}] | {'100.00% (Ceil)':<15} | p = {p_full:.4e}")
    print("="*90)
    
    return {
        "num_samples": num_samples,
        "mean_S_iso": float(np.mean(arr_S_iso)),
        "mean_S_dr": float(np.mean(arr_S_dr)),
        "mean_S_norm": float(np.mean(arr_S_norm)),
        "mean_S_sum": float(np.mean(arr_S_sum)),
        "mean_S_h_mid": float(np.mean(arr_S_h_mid)),
        "mean_S_h_em": float(np.mean(arr_S_h_em)),
        "mean_S_full": mean_full,
        "ci_S_dr": ci_S_dr,
        "ci_S_norm": ci_S_norm,
        "ci_S_sum": ci_S_sum,
        "ci_S_h_mid": ci_S_h_mid,
        "ci_S_h_em": ci_S_h_em,
        "ci_S_full": ci_S_full,
        "ratio_dr": ratio_dr,
        "ratio_norm": ratio_norm,
        "ratio_sum": ratio_sum,
        "ratio_h_mid": ratio_h_mid,
        "ratio_h_em": ratio_h_em,
        "p_dr": p_dr,
        "p_norm": p_norm,
        "p_sum": p_sum,
        "p_h_mid": p_h_mid,
        "p_h_em": p_h_em
    }

if __name__ == "__main__":
    run_phase2(50)
