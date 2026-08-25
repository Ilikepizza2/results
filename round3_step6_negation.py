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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoTokenizer

from env import setup_env
from fixtures import build_fixtures, build_negation_fixtures
from capture import capture_kv_from_ids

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

def run_e10():
    t_start = time.time()
    print("=" * 80, flush=True)
    print("ROUND 3 - STEP 6: E10 Lexical-Disjoint Semantic Negation Probing (N=300, V-only)", flush=True)
    print("=" * 80, flush=True)
    
    os.makedirs("results", exist_ok=True)
    
    model, tokenizer = setup_env()
    for p in model.parameters():
        p.requires_grad = False
    num_layers = model.config.num_hidden_layers
    device = model.device
    
    print("Building 300 negation fixture pairs (lexical disjoint summaries)...", flush=True)
    fix_300 = build_fixtures(tokenizer, 300)
    neg_300 = build_negation_fixtures(tokenizer, 300)
    
    # Preallocate feature arrays: 600 samples (300 authentic, 300 negated) x 256 dims (V-only)
    features_sum_neg = {l: np.zeros((600, 256), dtype=np.float32) for l in range(num_layers)}
    features_dr_neg = {l: np.zeros((600, 256), dtype=np.float32) for l in range(num_layers)}
    labels_neg = np.array([0] * 300 + [1] * 300, dtype=np.int32)
    groups_neg = np.array(list(range(300)) + list(range(300)), dtype=np.int32)
    
    print("Extracting pre-RoPE V features across 28 layers for 300 fixtures...", flush=True)
    for i in range(300):
        nfix = neg_300[i]
        doc_a = nfix["doc_A"]
        doc_b = nfix["doc_B"]
        t_idx = nfix["target_idx"]
        
        toks_a = tokenizer(doc_a, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        toks_b = tokenizer(doc_b, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        N_a = toks_a.shape[1]
        
        # 1. Double-read [D ; D]
        double_a = torch.cat([toks_a, toks_a], dim=1)
        double_b = torch.cat([toks_b, toks_b], dim=1)
        kv_dr_a = capture_kv_from_ids(model, double_a)
        kv_dr_b = capture_kv_from_ids(model, double_b)
        
        # 2. Summary-prefix [summary ; C1] (using lexical disjoint summary)
        sum_text_a = fix_300[i]["summary_A"]
        sum_text_b = fix_300[i]["summary_B"]
        toks_sum_a = tokenizer(sum_text_a, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        toks_sum_b = tokenizer(sum_text_b, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        
        toks_c1 = toks_a[:, :t_idx + 16]
        sum_c1_a = torch.cat([toks_sum_a, toks_c1], dim=1)
        sum_c1_b = torch.cat([toks_sum_b, toks_c1], dim=1)
        
        kv_sum_a = capture_kv_from_ids(model, sum_c1_a)
        kv_sum_b = capture_kv_from_ids(model, sum_c1_b)
        
        pos_dr = N_a + t_idx
        pos_sum_a = toks_sum_a.shape[1] + t_idx
        pos_sum_b = toks_sum_b.shape[1] + t_idx
        
        for l in range(num_layers):
            va_dr = kv_dr_a[l][1][:, pos_dr, :].reshape(-1).cpu().numpy()
            vb_dr = kv_dr_b[l][1][:, pos_dr, :].reshape(-1).cpu().numpy()
            features_dr_neg[l][i] = va_dr
            features_dr_neg[l][300 + i] = vb_dr
            
            va_sum = kv_sum_a[l][1][:, pos_sum_a, :].reshape(-1).cpu().numpy()
            vb_sum = kv_sum_b[l][1][:, pos_sum_b, :].reshape(-1).cpu().numpy()
            features_sum_neg[l][i] = va_sum
            features_sum_neg[l][300 + i] = vb_sum
            
        if (i + 1) % 50 == 0:
            print(f"  Extracted {i+1}/300 negation fixtures", flush=True)

    print("Training standardized negation probes across 5 seeds...", flush=True)
    seeds = [42, 123, 456, 789, 999]
    acc_neg_sum = []
    acc_neg_dr = []
    
    e10_raw_rows = []
    for l in range(num_layers):
        X_sum = features_sum_neg[l]
        X_dr = features_dr_neg[l]
        
        accs_sum, accs_dr = [], []
        for s in seeds:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=s)
            tr_idx, te_idx = next(gss.split(X_sum, labels_neg, groups=groups_neg))
            
            clf_sum = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
            clf_sum.fit(X_sum[tr_idx], labels_neg[tr_idx])
            accs_sum.append(clf_sum.score(X_sum[te_idx], labels_neg[te_idx]))
            
            clf_dr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
            clf_dr.fit(X_dr[tr_idx], labels_neg[tr_idx])
            accs_dr.append(clf_dr.score(X_dr[te_idx], labels_neg[te_idx]))
            
        m_sum = float(np.mean(accs_sum))
        m_dr = float(np.mean(accs_dr))
        acc_neg_sum.append(m_sum)
        acc_neg_dr.append(m_dr)
        
        e10_raw_rows.append({
            "layer": l,
            "acc_summary_negation_V": m_sum,
            "acc_dr_negation_V": m_dr
        })
        print(f"E10 L{l:02d} | Summary-Prefix Negation (V-only) = {m_sum:.4f} | Double-Read Negation (V-only) = {m_dr:.4f}", flush=True)

    ci_neg_sum = bootstrap_ci(np.array(acc_neg_sum), 10000)
    ci_neg_dr = bootstrap_ci(np.array(acc_neg_dr), 10000)
    
    summary_e10 = {
        "experiment": "E10",
        "n_fixtures": 300,
        "seed": 42,
        "wall_time_s": time.time() - t_start,
        "lexical_disjoint": True,
        "mean_acc_summary_prefix_negation_V": float(np.mean(acc_neg_sum)),
        "ci_summary_negation": [float(ci_neg_sum[0]), float(ci_neg_sum[1])],
        "peak_summary_negation": float(np.max(acc_neg_sum)),
        "peak_layer_summary": int(np.argmax(acc_neg_sum)),
        "mean_acc_dr_negation_V": float(np.mean(acc_neg_dr)),
        "ci_dr_negation": [float(ci_neg_dr[0]), float(ci_neg_dr[1])],
        "peak_dr_negation": float(np.max(acc_neg_dr)),
        "peak_layer_dr": int(np.argmax(acc_neg_dr))
    }

    with open("results/E10_raw.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(e10_raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(e10_raw_rows)
        
    with open("results/E10_summary.json", "w") as f:
        json.dump(summary_e10, f, indent=2)
        
    wall_time_total = time.time() - t_start
    print(f"\n==================================================", flush=True)
    print(f"E10 LEXICAL-DISJOINT NEGATION PROBING COMPLETE in {wall_time_total:.1f}s", flush=True)
    print(f"Peak RSS: {get_peak_rss_mb():.1f} MB", flush=True)
    print(f"==================================================", flush=True)

if __name__ == "__main__":
    run_e10()
