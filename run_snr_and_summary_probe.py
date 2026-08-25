import os
import time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoTokenizer

from env import setup_env
from fixtures import build_fixtures
from capture import capture_kv_from_ids

def run_snr_and_summary_probe():
    print("==================================================")
    print("SNR / EFFECT SIZE ANALYSIS & SUMMARY-PREFIX PROBING (N=300)")
    print("==================================================")
    
    model, tokenizer = setup_env()
    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    device = model.device
    
    print("Building 300 minimal pairs across 10 contrast families...")
    fixtures = build_fixtures(tokenizer, 300)
    
    # Trackers for SNR / effect size across 300 pairs
    # SNR = ||V_A - V_B|| / (0.5 * (||V_A|| + ||V_B||)) at target token position
    snr_v_layers = {l: [] for l in range(num_layers)}
    snr_k_layers = {l: [] for l in range(num_layers)}
    
    # Norm ratios: ||K_dr|| / ||K_iso|| and ||V_dr|| / ||V_iso||
    norm_ratio_k_layers = {l: [] for l in range(num_layers)}
    norm_ratio_v_layers = {l: [] for l in range(num_layers)}
    
    # Feature matrices for Summary-Prefix probing [summary ; C1] at N=300
    features_sum_target = {l: np.zeros((600, 512), dtype=np.float32) for l in range(num_layers)}
    labels = np.array([0] * 300 + [1] * 300, dtype=np.int32)
    pair_groups = np.array(list(range(300)) + list(range(300)), dtype=np.int32)
    
    t0 = time.time()
    for i, fix in enumerate(fixtures):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"Processing pair {i+1}/300... (elapsed: {time.time() - t0:.1f}s)")
            
        doc_a = fix["doc_A"]
        doc_b = fix["doc_B"]
        t_idx = fix["target_idx"]
        split_pos = fix["split_pos"]
        sum_a = fix["summary_A"]
        sum_b = fix["summary_B"]
        
        toks_doc_a = tokenizer(doc_a, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        toks_doc_b = tokenizer(doc_b, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        N_doc_a = toks_doc_a.shape[1]
        
        toks_c1_a = toks_doc_a[:, :split_pos]
        N_c1 = toks_c1_a.shape[1]
        
        # 1. Capture single-pass C1 (Isolated)
        kv_iso_c1 = capture_kv_from_ids(model, toks_c1_a)
        
        # 2. Capture double-read [D ; D]
        double_a = torch.cat([toks_doc_a, toks_doc_a], dim=1)
        double_b = torch.cat([toks_doc_b, toks_doc_b], dim=1)
        kv_2a = capture_kv_from_ids(model, double_a)
        kv_2b = capture_kv_from_ids(model, double_b)
        
        target_pos_copy2 = N_doc_a + t_idx
        
        for l in range(num_layers):
            ka_dr, va_dr = kv_2a[l]
            kb_dr, vb_dr = kv_2b[l]
            
            # Slice target token vectors: shape (num_kv_heads, head_dim) -> (2, 128)
            ka_t = ka_dr[:, target_pos_copy2, :]
            va_t = va_dr[:, target_pos_copy2, :]
            kb_t = kb_dr[:, target_pos_copy2, :]
            vb_t = vb_dr[:, target_pos_copy2, :]
            
            # Difference norm and mean vector norm
            diff_v = torch.norm(va_t - vb_t, p=2).item()
            mean_norm_v = 0.5 * (torch.norm(va_t, p=2).item() + torch.norm(vb_t, p=2).item()) + 1e-8
            snr_v_layers[l].append(diff_v / mean_norm_v)
            
            diff_k = torch.norm(ka_t - kb_t, p=2).item()
            mean_norm_k = 0.5 * (torch.norm(ka_t, p=2).item() + torch.norm(kb_t, p=2).item()) + 1e-8
            snr_k_layers[l].append(diff_k / mean_norm_k)
            
            # Norm ratios across entire C1 chunk
            k_iso_c1 = kv_iso_c1[l][0]
            v_iso_c1 = kv_iso_c1[l][1]
            k_dr_c1 = ka_dr[:, N_doc_a : N_doc_a + N_c1, :]
            v_dr_c1 = va_dr[:, N_doc_a : N_doc_a + N_c1, :]
            
            ratio_k = (torch.norm(k_dr_c1, p=2) / (torch.norm(k_iso_c1, p=2) + 1e-8)).item()
            ratio_v = (torch.norm(v_dr_c1, p=2) / (torch.norm(v_iso_c1, p=2) + 1e-8)).item()
            norm_ratio_k_layers[l].append(ratio_k)
            norm_ratio_v_layers[l].append(ratio_v)
            
        # 3. Capture Summary-Prefix [summary ; C1] for N=300 probing
        toks_sum_a = tokenizer(sum_a, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        toks_sum_b = tokenizer(sum_b, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        N_sum_a = toks_sum_a.shape[1]
        N_sum_b = toks_sum_b.shape[1]
        
        sum_c1_a = torch.cat([toks_sum_a, toks_c1_a], dim=1)
        sum_c1_b = torch.cat([toks_sum_b, toks_c1_a], dim=1)
        
        kv_sum_a = capture_kv_from_ids(model, sum_c1_a)
        kv_sum_b = capture_kv_from_ids(model, sum_c1_b)
        
        pos_sum_a = N_sum_a + t_idx
        pos_sum_b = N_sum_b + t_idx
        
        for l in range(num_layers):
            ka_s, va_s = kv_sum_a[l]
            kb_s, vb_s = kv_sum_b[l]
            
            feat_a = np.concatenate([ka_s[:, pos_sum_a, :].reshape(-1).numpy(), va_s[:, pos_sum_a, :].reshape(-1).numpy()])
            feat_b = np.concatenate([kb_s[:, pos_sum_b, :].reshape(-1).numpy(), vb_s[:, pos_sum_b, :].reshape(-1).numpy()])
            
            features_sum_target[l][i] = feat_a
            features_sum_target[l][300 + i] = feat_b

    print(f"\nExtraction complete in {time.time() - t0:.1f}s.")
    
    # ----------------------------------------------------
    # Report SNR / Effect Size & Norm Ratios
    # ----------------------------------------------------
    mean_snr_v = [float(np.mean(snr_v_layers[l])) for l in range(num_layers)]
    mean_snr_k = [float(np.mean(snr_k_layers[l])) for l in range(num_layers)]
    mean_ratio_k = [float(np.mean(norm_ratio_k_layers[l])) for l in range(num_layers)]
    mean_ratio_v = [float(np.mean(norm_ratio_v_layers[l])) for l in range(num_layers)]
    
    print("\n" + "="*80)
    print("SIGNAL-TO-NOISE RATIO (SNR) & NORM SCALING PER LAYER")
    print("="*80)
    print(f"{'Layer':<6} | {'SNR_V (||V_A-V_B||/||V||)':<26} | {'SNR_K (||K_A-K_B||/||K||)':<26} | {'||K_dr||/||K_iso||':<18} | {'||V_dr||/||V_iso||'}")
    print("-" * 80)
    for l in range(num_layers):
        print(f"L{l:02d}   | {mean_snr_v[l]:.6f} ({mean_snr_v[l]*100:.3f}%)             | {mean_snr_k[l]:.6f} ({mean_snr_k[l]*100:.3f}%)             | {mean_ratio_k[l]:.4f}             | {mean_ratio_v[l]:.4f}")
    print("="*80)
    print(f"Layer 11 SNR_V: {mean_snr_v[11]:.6f} ({mean_snr_v[11]*100:.4f}% of state norm)")
    print(f"Layer 11 SNR_K: {mean_snr_k[11]:.6f} ({mean_snr_k[11]*100:.4f}% of state norm)")
    print(f"Overall Mean SNR_V: {np.mean(mean_snr_v):.6f} | Overall Mean SNR_K: {np.mean(mean_snr_k):.6f}")
    
    # ----------------------------------------------------
    # Train Standardized Probes on Summary-Prefix States (N=300)
    # ----------------------------------------------------
    print("\n--- Training Standardized Probes on Summary-Prefix States [summary ; C1] (5 seeds) ---")
    seeds = [42, 123, 456, 789, 999]
    acc_sum_kv, acc_sum_k, acc_sum_v = [], [], []
    
    for l in range(num_layers):
        X_all = features_sum_target[l]
        X_k = X_all[:, :256]
        X_v = X_all[:, 256:]
        y = labels
        
        accs_kv, accs_k, accs_v = [], [], []
        for s in seeds:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=s)
            tr_idx, te_idx = next(gss.split(X_all, y, groups=pair_groups))
            
            clf_kv = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
            clf_kv.fit(X_all[tr_idx], y[tr_idx])
            accs_kv.append(clf_kv.score(X_all[te_idx], y[te_idx]))
            
            clf_k = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
            clf_k.fit(X_k[tr_idx], y[tr_idx])
            accs_k.append(clf_k.score(X_k[te_idx], y[te_idx]))
            
            clf_v = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
            clf_v.fit(X_v[tr_idx], y[tr_idx])
            accs_v.append(clf_v.score(X_v[te_idx], y[te_idx]))
            
        m_kv = float(np.mean(accs_kv))
        m_k = float(np.mean(accs_k))
        m_v = float(np.mean(accs_v))
        acc_sum_kv.append(m_kv)
        acc_sum_k.append(m_k)
        acc_sum_v.append(m_v)
        print(f"Layer {l:2d}: Summary-Prefix K+V = {m_kv:.4f} | K-only = {m_k:.4f} | V-only = {m_v:.4f}")
        
    mean_sum_kv = float(np.mean(acc_sum_kv))
    peak_sum_kv = float(np.max(acc_sum_kv))
    peak_layer_sum = int(np.argmax(acc_sum_kv))
    
    def bootstrap_ci(arr, n_boot=2000):
        rng = np.random.default_rng(42)
        boot_means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
        return np.percentile(boot_means, [2.5, 97.5])
        
    ci_sum_kv = bootstrap_ci(acc_sum_kv)
    
    print("\n" + "="*80)
    print("SUMMARY-PREFIX PROBING RESULTS (N=300, 5-Seed GroupSplit)")
    print("="*80)
    print(f"Mean Summary-Prefix Probe Accuracy: {mean_sum_kv:.4f}  [95% CI: {ci_sum_kv[0]:.4f}, {ci_sum_kv[1]:.4f}] (Peak: {peak_sum_kv:.4f} at Layer {peak_layer_sum})")
    print(f"Mean K-only Acc: {np.mean(acc_sum_k):.4f} | Mean V-only Acc: {np.mean(acc_sum_v):.4f}")
    print("="*80)
    
    return {
        "mean_snr_v": mean_snr_v,
        "mean_snr_k": mean_snr_k,
        "mean_ratio_k": mean_ratio_k,
        "mean_ratio_v": mean_ratio_v,
        "acc_sum_kv": acc_sum_kv,
        "acc_sum_k": acc_sum_k,
        "acc_sum_v": acc_sum_v,
        "mean_sum_kv": mean_sum_kv,
        "peak_sum_kv": peak_sum_kv,
        "peak_layer_sum": peak_layer_sum,
        "ci_sum_kv": ci_sum_kv
    }

if __name__ == "__main__":
    run_snr_and_summary_probe()
