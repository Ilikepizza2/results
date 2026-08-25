import os
import time
import numpy as np
import scipy.stats as stats
import torch
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

from env import setup_env
from fixtures import build_fixtures, CROSS_DOMAIN_TEXTS
from capture import capture_kv_from_ids
from splice import build_cache_from_pre_rope, compute_continuation_kl_divergence, evaluate_task_probe_logit_diff

def run_phase4(num_samples: int = 50):
    print("==================================================")
    print("PHASE 4 (REVISED): Delta Oracle Upper Bound vs EPIC First-k Baseline")
    print("==================================================")
    
    model, tokenizer = setup_env()
    num_layers = model.config.num_hidden_layers
    device = model.device
    
    print(f"Building {num_samples} fixtures across 10 contrast families...")
    fixtures = build_fixtures(tokenizer, num_samples)
    
    cont_text = " Historical curators examine and document this cataloged item in museum archives."
    cont_toks = tokenizer(cont_text, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :25]
    
    all_deltas = []
    all_chunk_indices = []
    
    # Matched-budget 5% repair metrics (Standard Condition)
    kl_unrepaired = []
    kl_first_k = []
    kl_l1_rule = []
    kl_delta_oracle = []
    kl_full_ceiling = []
    
    # Cross-Domain Neighbor Condition (Chunk C2 tested beside genuine networking/systems text)
    kl_cross_unrep = []
    kl_cross_first_k = []
    kl_cross_delta = []
    
    mean_delta_magnitudes = []
    
    t0 = time.time()
    for i in range(num_samples):
        if (i + 1) % 15 == 0 or i == 0:
            print(f"Processing sample {i+1}/{num_samples}... (elapsed: {time.time() - t0:.1f}s)")
            
        fix = fixtures[i]
        doc_a = fix["doc_A"]
        split_pos = fix["split_pos"]
        
        # Genuine cross-domain text (computer networking / distributed systems)
        cross_text = CROSS_DOMAIN_TEXTS[i % len(CROSS_DOMAIN_TEXTS)]
        toks_cross_pfx = tokenizer(cross_text, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :180].to(device)
        N_cross_pfx = toks_cross_pfx.shape[1]
        
        toks_doc = tokenizer(doc_a, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        N_doc = toks_doc.shape[1]
        
        toks_c1 = toks_doc[:, :split_pos]
        toks_c2 = toks_doc[:, split_pos:]
        
        N_c1 = toks_c1.shape[1]
        N_c2 = toks_c2.shape[1]
        
        # Native reference for doc
        cache_ref = DynamicCache()
        with torch.no_grad():
            _ = model(input_ids=toks_doc, past_key_values=cache_ref, use_cache=True)
            
        # Capture pre-RoPE KV
        kv_full = capture_kv_from_ids(model, toks_doc)
        kv_c1 = capture_kv_from_ids(model, toks_c1)
        kv_c2_iso = capture_kv_from_ids(model, toks_c2)
        kv_cross_pfx = capture_kv_from_ids(model, toks_cross_pfx)
        
        # Compute pure contextual pre-RoPE delta for interior chunk C2
        delta_matrix = np.zeros((num_layers, N_c2), dtype=np.float32)
        layer1_deviations = np.zeros(N_c2, dtype=np.float32)
        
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
                layer1_deviations = diff
                
        token_deltas = delta_matrix.mean(axis=0)
        mean_delta_magnitudes.append(np.mean(token_deltas))
        
        for t_i in range(N_c2):
            all_deltas.append(token_deltas[t_i])
            all_chunk_indices.append(t_i)
            
        # Matched budget k = 5% of chunk tokens
        budget_k = max(1, int(np.ceil(0.05 * N_c2)))
        
        first_k_indices = np.arange(budget_k)
        l1_topk = np.argsort(layer1_deviations)[-budget_k:]
        delta_topk = np.argsort(token_deltas)[-budget_k:]
        
        # --- Standard Condition (Same Left Context C1) ---
        # Arm 1: Unrepaired (C1 + C2_iso)
        kv_unrep = {l: (torch.cat([kv_c1[l][0], kv_c2_iso[l][0]], dim=1), torch.cat([kv_c1[l][1], kv_c2_iso[l][1]], dim=1)) for l in range(num_layers)}
        cache_unrep = build_cache_from_pre_rope(model, kv_unrep, N_doc)
        
        # Arm 2: EPIC First-k (Left boundary 5% patch)
        kv_first_k = {}
        for l in range(num_layers):
            k1, v1 = kv_c1[l]
            k2, v2 = kv_c2_iso[l]
            k2_rep, v2_rep = k2.clone(), v2.clone()
            k_fp = kv_full[l][0][:, N_c1 : N_doc, :]
            v_fp = kv_full[l][1][:, N_c1 : N_doc, :]
            for idx in first_k_indices:
                k2_rep[:, idx, :] = k_fp[:, idx, :]
                v2_rep[:, idx, :] = v_fp[:, idx, :]
            kv_first_k[l] = (torch.cat([k1, k2_rep], dim=1), torch.cat([v1, v2_rep], dim=1))
        cache_first_k = build_cache_from_pre_rope(model, kv_first_k, N_doc)
        
        # Arm 3: Layer-1 Selection Rule (with Oracle Patching)
        kv_l1 = {}
        for l in range(num_layers):
            k1, v1 = kv_c1[l]
            k2, v2 = kv_c2_iso[l]
            k2_rep, v2_rep = k2.clone(), v2.clone()
            k_fp = kv_full[l][0][:, N_c1 : N_doc, :]
            v_fp = kv_full[l][1][:, N_c1 : N_doc, :]
            for idx in l1_topk:
                k2_rep[:, idx, :] = k_fp[:, idx, :]
                v2_rep[:, idx, :] = v_fp[:, idx, :]
            kv_l1[l] = (torch.cat([k1, k2_rep], dim=1), torch.cat([v1, v2_rep], dim=1))
        cache_l1 = build_cache_from_pre_rope(model, kv_l1, N_doc)
        
        # Arm 4: Delta Signature (Greedy Oracle Upper Bound)
        kv_delta = {}
        for l in range(num_layers):
            k1, v1 = kv_c1[l]
            k2, v2 = kv_c2_iso[l]
            k2_rep, v2_rep = k2.clone(), v2.clone()
            k_fp = kv_full[l][0][:, N_c1 : N_doc, :]
            v_fp = kv_full[l][1][:, N_c1 : N_doc, :]
            for idx in delta_topk:
                k2_rep[:, idx, :] = k_fp[:, idx, :]
                v2_rep[:, idx, :] = v_fp[:, idx, :]
            kv_delta[l] = (torch.cat([k1, k2_rep], dim=1), torch.cat([v1, v2_rep], dim=1))
        cache_delta = build_cache_from_pre_rope(model, kv_delta, N_doc)
        
        # Arm 5: Full Spliced Ceiling
        kv_ceil = {l: (torch.cat([kv_c1[l][0], kv_full[l][0][:, N_c1 : N_doc, :]], dim=1), torch.cat([kv_c1[l][1], kv_full[l][1][:, N_c1 : N_doc, :]], dim=1)) for l in range(num_layers)}
        cache_ceil = build_cache_from_pre_rope(model, kv_ceil, N_doc)
        
        kl_un = compute_continuation_kl_divergence(model, cache_ref, cache_unrep, cont_toks)
        kl_fk = compute_continuation_kl_divergence(model, cache_ref, cache_first_k, cont_toks)
        kl_l1_val = compute_continuation_kl_divergence(model, cache_ref, cache_l1, cont_toks)
        kl_d = compute_continuation_kl_divergence(model, cache_ref, cache_delta, cont_toks)
        kl_cl = compute_continuation_kl_divergence(model, cache_ref, cache_ceil, cont_toks)
        
        kl_unrepaired.append(kl_un)
        kl_first_k.append(kl_fk)
        kl_l1_rule.append(kl_l1_val)
        kl_delta_oracle.append(kl_d)
        kl_full_ceiling.append(kl_cl)
        
        # --- Cross-Domain Neighbor Condition ---
        toks_cross_full = torch.cat([toks_cross_pfx, toks_c2], dim=1)
        N_cross = toks_cross_full.shape[1]
        
        # Native cross reference
        cache_cross_ref = DynamicCache()
        with torch.no_grad():
            _ = model(input_ids=toks_cross_full, past_key_values=cache_cross_ref, use_cache=True)
            
        # HOISTED: Capture cross-full pre-RoPE ONCE outside layer loop
        kv_cross_full = capture_kv_from_ids(model, toks_cross_full)
        
        # Cross Arm 1: Unrepaired
        kv_cross_unrep = {l: (torch.cat([kv_cross_pfx[l][0], kv_c2_iso[l][0]], dim=1), torch.cat([kv_cross_pfx[l][1], kv_c2_iso[l][1]], dim=1)) for l in range(num_layers)}
        cache_cross_unrep = build_cache_from_pre_rope(model, kv_cross_unrep, N_cross)
        
        # Cross Arm 2: EPIC First-k
        # Cross Arm 3: Offline Delta Top-k
        kv_cross_fk = {}
        kv_cross_d = {}
        for l in range(num_layers):
            k1_n, v1_n = kv_cross_pfx[l]
            k2, v2 = kv_c2_iso[l]
            k2_fk, v2_fk = k2.clone(), v2.clone()
            k2_d, v2_d = k2.clone(), v2.clone()
            
            k_cross_fp = kv_cross_full[l][0][:, N_cross_pfx : N_cross, :]
            v_cross_fp = kv_cross_full[l][1][:, N_cross_pfx : N_cross, :]
            
            for idx in first_k_indices:
                k2_fk[:, idx, :] = k_cross_fp[:, idx, :]
                v2_fk[:, idx, :] = v_cross_fp[:, idx, :]
            for idx in delta_topk:
                k2_d[:, idx, :] = k_cross_fp[:, idx, :]
                v2_d[:, idx, :] = v_cross_fp[:, idx, :]
                
            kv_cross_fk[l] = (torch.cat([k1_n, k2_fk], dim=1), torch.cat([v1_n, v2_fk], dim=1))
            kv_cross_d[l] = (torch.cat([k1_n, k2_d], dim=1), torch.cat([v1_n, v2_d], dim=1))
            
        cache_cross_fk = build_cache_from_pre_rope(model, kv_cross_fk, N_cross)
        cache_cross_d = build_cache_from_pre_rope(model, kv_cross_d, N_cross)
        
        kl_cross_unrep.append(compute_continuation_kl_divergence(model, cache_cross_ref, cache_cross_unrep, cont_toks))
        kl_cross_first_k.append(compute_continuation_kl_divergence(model, cache_cross_ref, cache_cross_fk, cont_toks))
        kl_cross_delta.append(compute_continuation_kl_divergence(model, cache_cross_ref, cache_cross_d, cont_toks))

    overall_mean_delta = float(np.mean(mean_delta_magnitudes))
    corr_idx, pval_idx = stats.spearmanr(all_deltas, all_chunk_indices)
    
    # Paired Statistics: Delta Oracle vs EPIC First-k
    arr_un = np.array(kl_unrepaired)
    arr_fk = np.array(kl_first_k)
    arr_l1 = np.array(kl_l1_rule)
    arr_d = np.array(kl_delta_oracle)
    
    # Paired difference: delta - first_k (negative means delta is better)
    paired_diff_std = arr_d - arr_fk
    t_stat_std, p_val_std = stats.ttest_rel(arr_d, arr_fk)
    
    arr_cross_un = np.array(kl_cross_unrep)
    arr_cross_fk = np.array(kl_cross_first_k)
    arr_cross_d = np.array(kl_cross_delta)
    paired_diff_cross = arr_cross_d - arr_cross_fk
    t_stat_cross, p_val_cross = stats.ttest_rel(arr_cross_d, arr_cross_fk)
    
    def bootstrap_ci(arr, n_boot=2000):
        rng = np.random.default_rng(42)
        boot_means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
        return np.percentile(boot_means, [2.5, 97.5])
        
    ci_un = bootstrap_ci(arr_un)
    ci_fk = bootstrap_ci(arr_fk)
    ci_l1 = bootstrap_ci(arr_l1)
    ci_d = bootstrap_ci(arr_d)
    ci_paired_diff_std = bootstrap_ci(paired_diff_std)
    
    ci_cross_un = bootstrap_ci(arr_cross_un)
    ci_cross_fk = bootstrap_ci(arr_cross_fk)
    ci_cross_d = bootstrap_ci(arr_cross_d)
    ci_paired_diff_cross = bootstrap_ci(paired_diff_cross)
    
    print("\n" + "="*80)
    print("PHASE 4 (REVISED): DELTA ORACLE UPPER BOUND VS EPIC FIRST-K")
    print("="*80)
    print(f"Sample Count: N = {num_samples} fixtures")
    print(f"Mean Pre-RoPE Contextual Drift:           {overall_mean_delta:.4f}")
    print(f"Spearman rho with Chunk Token Index t:    {corr_idx:.4f} (p = {pval_idx:.4e})")
    print("-" * 80)
    print("--- 1. STANDARD CONDITION (Matched 5% Budget Selective Repair) ---")
    print(f"Mean KL - Unrepaired Chunk:              {np.mean(arr_un):.5f}  [95% CI: {ci_un[0]:.5f}, {ci_un[1]:.5f}]")
    print(f"Mean KL - EPIC First-k (Left Boundary):  {np.mean(arr_fk):.5f}  [95% CI: {ci_fk[0]:.5f}, {ci_fk[1]:.5f}]")
    print(f"Mean KL - Layer-1 Rule (Oracle Patching): {np.mean(arr_l1):.5f}  [95% CI: {ci_l1[0]:.5f}, {ci_l1[1]:.5f}]")
    print(f"Mean KL - Delta Oracle Upper Bound:      {np.mean(arr_d):.5f}  [95% CI: {ci_d[0]:.5f}, {ci_d[1]:.5f}]")
    print(f"Paired Difference (Delta - EPIC First-k): {np.mean(paired_diff_std):+.5f}  [95% CI: {ci_paired_diff_std[0]:+.5f}, {ci_paired_diff_std[1]:+.5f}] (t={t_stat_std:.2f}, p={p_val_std:.4f})")
    print("-" * 80)
    print("--- 2. GENUINE CROSS-DOMAIN TRANSFER (Tested beside novel systems text) ---")
    print(f"Mean KL - Cross Unrepaired:              {np.mean(arr_cross_un):.5f}  [95% CI: {ci_cross_un[0]:.5f}, {ci_cross_un[1]:.5f}]")
    print(f"Mean KL - Cross EPIC First-k:            {np.mean(arr_cross_fk):.5f}  [95% CI: {ci_cross_fk[0]:.5f}, {ci_cross_fk[1]:.5f}]")
    print(f"Mean KL - Cross Offline Delta Repair:    {np.mean(arr_cross_d):.5f}  [95% CI: {ci_cross_d[0]:.5f}, {ci_cross_d[1]:.5f}]")
    print(f"Cross Paired Difference (Delta - EPIC):  {np.mean(paired_diff_cross):+.5f}  [95% CI: {ci_paired_diff_cross[0]:+.5f}, {ci_paired_diff_cross[1]:+.5f}] (t={t_stat_cross:.2f}, p={p_val_cross:.4f})")
    print("="*80)
    
    return {
        "num_samples": num_samples,
        "mean_delta": overall_mean_delta,
        "corr_index": corr_idx,
        "kl_un": float(np.mean(arr_un)),
        "kl_fk": float(np.mean(arr_fk)),
        "kl_l1": float(np.mean(arr_l1)),
        "kl_delta": float(np.mean(arr_d)),
        "ci_un": ci_un,
        "ci_fk": ci_fk,
        "ci_l1": ci_l1,
        "ci_d": ci_d,
        "paired_diff_std": float(np.mean(paired_diff_std)),
        "ci_paired_diff_std": ci_paired_diff_std,
        "p_val_std": p_val_std,
        "kl_cross_un": float(np.mean(arr_cross_un)),
        "kl_cross_fk": float(np.mean(arr_cross_fk)),
        "kl_cross_d": float(np.mean(arr_cross_d)),
        "paired_diff_cross": float(np.mean(paired_diff_cross)),
        "ci_paired_diff_cross": ci_paired_diff_cross,
        "p_val_cross": p_val_cross
    }

if __name__ == "__main__":
    run_phase4(50)
