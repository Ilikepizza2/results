import os
import sys
import time
import json
import csv
import subprocess
import resource
import math
import itertools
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

def run_e15():
    t_start = time.time()
    print("=" * 80, flush=True)
    print("ROUND 3 - STEP 4: E15 Negative-Gain Structure & Pairwise Interaction", flush=True)
    print("=" * 80, flush=True)
    
    os.makedirs("results", exist_ok=True)
    
    model, tokenizer = setup_env()
    for p in model.parameters():
        p.requires_grad = False
    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads
    device = model.device
    
    fixtures = build_fixtures(tokenizer, 20)
    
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

    print("Pre-capturing states and computing marginal profiles for 20 fixtures...", flush=True)
    e15_raw_rows = []
    
    pos_decile_counts_pos = np.zeros(10, dtype=np.float64)
    pos_decile_counts_neg = np.zeros(10, dtype=np.float64)
    
    delta_pos_list = []
    delta_neg_list = []
    attn_pos_list = []
    attn_neg_list = []
    
    corr_gain_pos_list = []
    corr_gain_delta_list = []
    corr_gain_attn_list = []
    
    pre_data_20 = []
    
    for i in range(20):
        fix = fixtures[i]
        doc_a = fix["doc_A"]
        split_pos = fix["split_pos"]
        prompt = fix["probe_prompt"]
        prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        prompt_len = prompt_ids.shape[1]
        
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
        
        delta_matrix = np.zeros((num_layers, N_c2), dtype=np.float32)
        for l in range(num_layers):
            k_iso_p, v_iso_p = kv_c2_iso[l]
            k_fp_c2 = kv_full[l][0][:, N_c1 : N_doc, :]
            v_fp_c2 = kv_full[l][1][:, N_c1 : N_doc, :]
            kv_iso_flat = torch.cat([k_iso_p, v_iso_p], dim=-1)
            kv_fp_flat = torch.cat([k_fp_c2, v_fp_c2], dim=-1)
            diff = torch.norm(kv_iso_flat - kv_fp_flat, p=2, dim=-1).mean(dim=0).cpu().numpy()
            mean_norm = float(torch.norm(kv_fp_flat, p=2, dim=-1).mean().item()) + 1e-8
            delta_matrix[l] = diff / mean_norm
        token_deltas = delta_matrix.mean(axis=0)
        
        entry = {
            "id": i,
            "N_c1": N_c1,
            "N_c2": N_c2,
            "N_doc": N_doc,
            "p_ref": p_ref,
            "log_p_ref": log_p_ref,
            "kv_full": kv_full,
            "kv_c1": kv_c1,
            "kv_c2_iso": kv_c2_iso
        }
        
        c_unrep = build_repaired_cache(entry, [])
        kl_base = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_unrep, cont_toks, N_doc)
        
        # Attention from probe's final token on unrepaired cache
        pos_ids_p = torch.arange(N_doc, N_doc + prompt_len, dtype=torch.long, device=device).unsqueeze(0)
        temp_c = DynamicCache()
        for l in range(num_layers):
            temp_c.update(c_unrep.layers[l].keys.clone(), c_unrep.layers[l].values.clone(), l)
        with torch.no_grad():
            out_attn = model(input_ids=prompt_ids, past_key_values=temp_c, position_ids=pos_ids_p, output_attentions=True, use_cache=True)
            
        # Average attention mass received by C2 tokens across layers and heads
        # out_attn.attentions[l][0, :, -1, N_c1:N_doc]
        c2_attn_mass = np.zeros(N_c2, dtype=np.float32)
        for l in range(num_layers):
            attn_heads = out_attn.attentions[l][0, :, -1, N_c1:N_doc].cpu().numpy() # (num_heads, N_c2)
            c2_attn_mass += attn_heads.mean(axis=0)
        c2_attn_mass /= float(num_layers)
        
        # Marginal gain scan
        gains = np.zeros(N_c2, dtype=np.float32)
        for t in range(N_c2):
            c_t = build_repaired_cache(entry, [t])
            kl_t = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_t, cont_toks, N_doc)
            gains[t] = kl_base - kl_t
            
            # Position relative decile (0..9)
            decile = min(9, int(math.floor((t / float(N_c2)) * 10)))
            is_pos = (gains[t] > 0)
            if is_pos:
                pos_decile_counts_pos[decile] += 1
                delta_pos_list.append(token_deltas[t])
                attn_pos_list.append(c2_attn_mass[t])
            else:
                pos_decile_counts_neg[decile] += 1
                delta_neg_list.append(token_deltas[t])
                attn_neg_list.append(c2_attn_mass[t])
                
            e15_raw_rows.append({
                "fixture_id": i,
                "token_idx": t,
                "position_decile": decile,
                "marginal_gain": float(gains[t]),
                "delta": float(token_deltas[t]),
                "attn_mass": float(c2_attn_mass[t]),
                "is_positive": is_pos
            })
            
        pos_indices = np.arange(N_c2)
        corr_gain_pos_list.append(float(stats.spearmanr(gains, pos_indices)[0]))
        corr_gain_delta_list.append(float(stats.spearmanr(gains, token_deltas)[0]))
        corr_gain_attn_list.append(float(stats.spearmanr(gains, c2_attn_mass)[0]))
        
        entry["gains"] = gains
        entry["kl_base"] = kl_base
        pre_data_20.append(entry)
        print(f"  Fixture {i+1:2d}/20 | pos gains: {np.sum(gains > 0)} | neg gains: {np.sum(gains < 0)} | Spearman(gain, pos) = {corr_gain_pos_list[-1]:.4f}", flush=True)

    # Normalize decile histograms
    hist_pos = (pos_decile_counts_pos / (np.sum(pos_decile_counts_pos) + 1e-8)).tolist()
    hist_neg = (pos_decile_counts_neg / (np.sum(pos_decile_counts_neg) + 1e-8)).tolist()

    # Pairwise interaction on 5 fixtures
    print("\n--- Running Pairwise Interaction Analysis on 5 Fixtures (Top 10 Singles) ---", flush=True)
    interaction_terms = []
    exceeds_20pct_count = 0
    total_pairs = 0
    e15_pairwise_rows = []
    
    for i in range(5):
        d = pre_data_20[i]
        gains = d["gains"]
        kl_base = d["kl_base"]
        p_ref, log_p_ref = d["p_ref"], d["log_p_ref"]
        N_doc = d["N_doc"]
        
        top10_idx = np.argsort(gains)[-10:].tolist()[::-1]
        
        for (t1, t2) in itertools.combinations(top10_idx, 2):
            g1 = float(gains[t1])
            g2 = float(gains[t2])
            
            c_pair = build_repaired_cache(d, [t1, t2])
            kl_pair = compute_candidate_kl_from_ref(model, p_ref, log_p_ref, c_pair, cont_toks, N_doc)
            g_pair = kl_base - kl_pair
            
            inter = g_pair - g1 - g2
            interaction_terms.append(inter)
            
            smaller_single = min(abs(g1), abs(g2))
            is_exceed = abs(inter) > (0.20 * smaller_single)
            if is_exceed:
                exceeds_20pct_count += 1
            total_pairs += 1
            
            e15_pairwise_rows.append({
                "fixture_id": i,
                "token_1": t1,
                "token_2": t2,
                "gain_1": g1,
                "gain_2": g2,
                "gain_pair": g_pair,
                "interaction": inter,
                "exceeds_20pct_threshold": is_exceed
            })
            
        print(f"  Fixture {i+1}/5 | 45 pairs evaluated | mean interaction = {np.mean(interaction_terms[-45:]):.5e}", flush=True)

    frac_exceeds = float(exceeds_20pct_count / float(total_pairs)) if total_pairs > 0 else 0.0

    summary_e15 = {
        "experiment": "E15",
        "seed": 42,
        "wall_time_s": time.time() - t_start,
        "position_decile_histogram_positive_gain": hist_pos,
        "position_decile_histogram_negative_gain": hist_neg,
        "mean_delta_positive_gain": float(np.mean(delta_pos_list)),
        "mean_delta_negative_gain": float(np.mean(delta_neg_list)),
        "mean_attn_mass_positive_gain": float(np.mean(attn_pos_list)),
        "mean_attn_mass_negative_gain": float(np.mean(attn_neg_list)),
        "spearman_gain_vs_position": float(np.mean(corr_gain_pos_list)),
        "spearman_gain_vs_delta": float(np.mean(corr_gain_delta_list)),
        "spearman_gain_vs_attn_mass": float(np.mean(corr_gain_attn_list)),
        "pairwise_interaction_mean": float(np.mean(interaction_terms)),
        "pairwise_interaction_std": float(np.std(interaction_terms)),
        "fraction_pairs_exceeding_20pct_interaction": frac_exceeds
    }

    with open("results/E15_raw.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(e15_raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e15_raw_rows)
        
    with open("results/E15_pairwise.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(e15_pairwise_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e15_pairwise_rows)
        
    with open("results/E15_summary.json", "w") as f:
        json.dump(summary_e15, f, indent=2)
        
    wall_time_total = time.time() - t_start
    print(f"\n==================================================", flush=True)
    print(f"E15 NEGATIVE-GAIN STRUCTURE COMPLETE in {wall_time_total:.1f}s", flush=True)
    print(f"Peak RSS: {get_peak_rss_mb():.1f} MB", flush=True)
    print(f"==================================================", flush=True)

if __name__ == "__main__":
    run_e15()
