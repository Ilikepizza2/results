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
from fixtures import build_fixtures, build_negation_fixtures
from capture import capture_kv_from_ids, capture_kv_and_attn_from_ids

def run_phase1():
    print("==================================================")
    print("PHASE 1 (RE-RUN): K vs V Breakdown, Standardization & Rigorous Probing")
    print("==================================================")
    
    model, tokenizer = setup_env()
    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads
    
    print("Building 300 minimal pairs across 10 contrast families...")
    fixtures = build_fixtures(tokenizer, 300)
    
    # ----------------------------------------------------
    # GATE 1a: Causality Check on Single-Pass KV
    # ----------------------------------------------------
    print("\n--- Running Gate 1a (Causality Check) ---")
    gate1a_passed = True
    max_causality_diff = 0.0
    
    for i in range(50):
        fix = fixtures[i]
        doc_a = fix["doc_A"]
        doc_b = fix["doc_B"]
        t_idx = fix["target_idx"]
        
        toks_a = tokenizer(doc_a, add_special_tokens=False, return_tensors="pt")["input_ids"]
        toks_b = tokenizer(doc_b, add_special_tokens=False, return_tensors="pt")["input_ids"]
        
        kv_a = capture_kv_from_ids(model, toks_a)
        kv_b = capture_kv_from_ids(model, toks_b)
        
        for l in range(num_layers):
            ka, va = kv_a[l]
            kb, vb = kv_b[l]
            diff_k = torch.max(torch.abs(ka[:, t_idx, :] - kb[:, t_idx, :])).item()
            diff_v = torch.max(torch.abs(va[:, t_idx, :] - vb[:, t_idx, :])).item()
            max_causality_diff = max(max_causality_diff, diff_k, diff_v)
            if diff_k != 0.0 or diff_v != 0.0:
                gate1a_passed = False
                print(f"FAILED causality check at pair {i}, layer {l}: diff_k={diff_k}, diff_v={diff_v}")
                break
        if not gate1a_passed:
            break
            
    print(f"Max causality diff on single-pass prefix: {max_causality_diff}")
    assert gate1a_passed, f"Gate 1a FAILED: Single pass prefix states differ by {max_causality_diff}"
    print(">>> GATE 1a PASSED: Causality strictly preserved (0.0 diff on identical prefix). <<<\n")
    
    # ----------------------------------------------------
    # Collect Double-Read States: [D_A ; D_A] and [D_B ; D_B]
    # ----------------------------------------------------
    print("Collecting double-read second-copy states for 300 pairs across 10 contrast families...")
    
    features_target = {l: np.zeros((600, 512), dtype=np.float32) for l in range(num_layers)}
    features_filler = {l: np.zeros((600, 512), dtype=np.float32) for l in range(num_layers)}
    labels = np.array([0] * 300 + [1] * 300, dtype=np.int32)
    pair_groups = np.array(list(range(300)) + list(range(300)), dtype=np.int32)
    
    copy_mass_per_layer_head = {l: [] for l in range(num_layers)}
    
    t0 = time.time()
    for i, fix in enumerate(fixtures):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"Processing pair {i+1}/300... (elapsed: {time.time() - t0:.1f}s)")
            
        doc_a = fix["doc_A"]
        doc_b = fix["doc_B"]
        t_idx = fix["target_idx"]
        f_idx = fix["filler_idx"]
        
        toks_a = tokenizer(doc_a, add_special_tokens=False, return_tensors="pt")["input_ids"]
        toks_b = tokenizer(doc_b, add_special_tokens=False, return_tensors="pt")["input_ids"]
        
        N_a = toks_a.shape[1]
        
        double_toks_a = torch.cat([toks_a, toks_a], dim=1)
        double_toks_b = torch.cat([toks_b, toks_b], dim=1)
        
        target_pos_copy2 = N_a + t_idx
        filler_pos_copy2 = N_a + f_idx
        
        compute_attn = (i < 20)
        if compute_attn:
            kv_2a, attentions_a = capture_kv_and_attn_from_ids(model, double_toks_a)
            seq_len_2 = double_toks_a.shape[1]
            for l_idx, layer_attn in enumerate(attentions_a):
                attn_mat = layer_attn[0]
                head_masses = []
                for h in range(num_heads):
                    head_pos_masses = []
                    for j in range(N_a, seq_len_2):
                        src_center = j - N_a
                        w_min = max(0, src_center - 3)
                        w_max = min(seq_len_2, src_center + 4)
                        mass = attn_mat[h, j, w_min:w_max].sum().item()
                        head_pos_masses.append(mass)
                    head_masses.append(np.mean(head_pos_masses))
                copy_mass_per_layer_head[l_idx].append(head_masses)
        else:
            kv_2a = capture_kv_from_ids(model, double_toks_a)
            
        kv_2b = capture_kv_from_ids(model, double_toks_b)
        
        for l in range(num_layers):
            ka, va = kv_2a[l]
            kb, vb = kv_2b[l]
            
            # K is [0..255], V is [256..511]
            ka_t = ka[:, target_pos_copy2, :].reshape(-1).numpy()
            va_t = va[:, target_pos_copy2, :].reshape(-1).numpy()
            feat_a_target = np.concatenate([ka_t, va_t])
            
            kb_t = kb[:, target_pos_copy2, :].reshape(-1).numpy()
            vb_t = vb[:, target_pos_copy2, :].reshape(-1).numpy()
            feat_b_target = np.concatenate([kb_t, vb_t])
            
            features_target[l][i] = feat_a_target
            features_target[l][300 + i] = feat_b_target
            
            ka_f = ka[:, filler_pos_copy2, :].reshape(-1).numpy()
            va_f = va[:, filler_pos_copy2, :].reshape(-1).numpy()
            feat_a_filler = np.concatenate([ka_f, va_f])
            
            kb_f = kb[:, filler_pos_copy2, :].reshape(-1).numpy()
            vb_f = vb[:, filler_pos_copy2, :].reshape(-1).numpy()
            feat_b_filler = np.concatenate([kb_f, vb_f])
            
            features_filler[l][i] = feat_a_filler
            features_filler[l][300 + i] = feat_b_filler

    print(f"\nFeature extraction complete in {time.time() - t0:.1f}s.")
    
    # ----------------------------------------------------
    # Group-Preserving Probing with K vs V Breakdown
    # Using StandardScaler + LogisticRegression
    # ----------------------------------------------------
    print("\n--- Training Standardized Probes across 5 seeds (K+V, K-only, V-only) ---")
    seeds = [42, 123, 456, 789, 999]
    
    acc_kv_layers = []
    acc_k_layers = []
    acc_v_layers = []
    acc_filler_layers = []
    
    for l in range(num_layers):
        X_all = features_target[l]
        X_k = X_all[:, :256]
        X_v = X_all[:, 256:]
        X_fil = features_filler[l]
        y = labels
        
        accs_kv, accs_k, accs_v, accs_fil = [], [], [], []
        
        for s in seeds:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=s)
            tr_idx, te_idx = next(gss.split(X_all, y, groups=pair_groups))
            
            # 1. K + V probe
            clf_kv = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
            clf_kv.fit(X_all[tr_idx], y[tr_idx])
            accs_kv.append(clf_kv.score(X_all[te_idx], y[te_idx]))
            
            # 2. K-only probe
            clf_k = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
            clf_k.fit(X_k[tr_idx], y[tr_idx])
            accs_k.append(clf_k.score(X_k[te_idx], y[te_idx]))
            
            # 3. V-only probe
            clf_v = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
            clf_v.fit(X_v[tr_idx], y[tr_idx])
            accs_v.append(clf_v.score(X_v[te_idx], y[te_idx]))
            
            # 4. Filler token probe (Locality)
            clf_f = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
            clf_f.fit(X_fil[tr_idx], y[tr_idx])
            accs_fil.append(clf_f.score(X_fil[te_idx], y[te_idx]))
            
        m_kv = np.mean(accs_kv)
        m_k = np.mean(accs_k)
        m_v = np.mean(accs_v)
        m_fil = np.mean(accs_fil)
        
        acc_kv_layers.append(m_kv)
        acc_k_layers.append(m_k)
        acc_v_layers.append(m_v)
        acc_filler_layers.append(m_fil)
        
        print(f"Layer {l:2d}: K+V = {m_kv:.4f} | K-only = {m_k:.4f} | V-only = {m_v:.4f} | Filler = {m_fil:.4f}")

    mean_kv = float(np.mean(acc_kv_layers))
    mean_k = float(np.mean(acc_k_layers))
    mean_v = float(np.mean(acc_v_layers))
    mean_fil = float(np.mean(acc_filler_layers))
    
    peak_kv = float(np.max(acc_kv_layers))
    peak_k = float(np.max(acc_k_layers))
    peak_v = float(np.max(acc_v_layers))
    
    peak_layer_kv = int(np.argmax(acc_kv_layers))
    peak_layer_k = int(np.argmax(acc_k_layers))
    peak_layer_v = int(np.argmax(acc_v_layers))
    
    # ----------------------------------------------------
    # Semantic Negation Probe Test (K+V, K-only, V-only)
    # ----------------------------------------------------
    print("\n--- Running Semantic Negation Probe Test (50 pairs, StandardScaler) ---")
    neg_fixtures = build_negation_fixtures(tokenizer, 50)
    num_neg = len(neg_fixtures)
    neg_features = {l: np.zeros((num_neg * 2, 512), dtype=np.float32) for l in range(num_layers)}
    neg_labels = np.array([0] * num_neg + [1] * num_neg, dtype=np.int32)
    neg_groups = np.array(list(range(num_neg)) + list(range(num_neg)), dtype=np.int32)
    
    for i, fix in enumerate(neg_fixtures):
        toks_a = tokenizer(fix["doc_A"], add_special_tokens=False, return_tensors="pt")["input_ids"]
        toks_b = tokenizer(fix["doc_B"], add_special_tokens=False, return_tensors="pt")["input_ids"]
        N_a = toks_a.shape[1]
        t_idx = fix["target_idx"]
        
        double_a = torch.cat([toks_a, toks_a], dim=1)
        double_b = torch.cat([toks_b, toks_b], dim=1)
        
        kv_2a = capture_kv_from_ids(model, double_a)
        kv_2b = capture_kv_from_ids(model, double_b)
        
        pos = N_a + t_idx
        for l in range(num_layers):
            ka, va = kv_2a[l]
            kb, vb = kv_2b[l]
            neg_features[l][i] = np.concatenate([ka[:, pos, :].reshape(-1).numpy(), va[:, pos, :].reshape(-1).numpy()])
            neg_features[l][num_neg + i] = np.concatenate([kb[:, pos, :].reshape(-1).numpy(), vb[:, pos, :].reshape(-1).numpy()])
            
    neg_kv_layers, neg_k_layers, neg_v_layers = [], [], []
    for l in range(num_layers):
        X_neg = neg_features[l]
        X_neg_k = X_neg[:, :256]
        X_neg_v = X_neg[:, 256:]
        
        accs_kv, accs_k, accs_v = [], [], []
        for s in seeds:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=s)
            tr_idx, te_idx = next(gss.split(X_neg, neg_labels, groups=neg_groups))
            
            clf_kv = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
            clf_kv.fit(X_neg[tr_idx], neg_labels[tr_idx])
            accs_kv.append(clf_kv.score(X_neg[te_idx], neg_labels[te_idx]))
            
            clf_k = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
            clf_k.fit(X_neg_k[tr_idx], neg_labels[tr_idx])
            accs_k.append(clf_k.score(X_neg_k[te_idx], neg_labels[te_idx]))
            
            clf_v = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
            clf_v.fit(X_neg_v[tr_idx], neg_labels[tr_idx])
            accs_v.append(clf_v.score(X_neg_v[te_idx], neg_labels[te_idx]))
            
        neg_kv_layers.append(np.mean(accs_kv))
        neg_k_layers.append(np.mean(accs_k))
        neg_v_layers.append(np.mean(accs_v))
        
    mean_neg_kv = float(np.mean(neg_kv_layers))
    mean_neg_k = float(np.mean(neg_k_layers))
    mean_neg_v = float(np.mean(neg_v_layers))
    
    peak_neg_kv = float(np.max(neg_kv_layers))
    peak_neg_k = float(np.max(neg_k_layers))
    peak_neg_v = float(np.max(neg_v_layers))
    
    peak_layer_neg_kv = int(np.argmax(neg_kv_layers))
    peak_layer_neg_k = int(np.argmax(neg_k_layers))
    peak_layer_neg_v = int(np.argmax(neg_v_layers))
    
    # 95% Bootstrap Confidence Intervals across seeds/folds
    def bootstrap_ci(arr, n_boot=2000):
        rng = np.random.default_rng(42)
        boot_means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
        return np.percentile(boot_means, [2.5, 97.5])
        
    ci_kv = bootstrap_ci(acc_kv_layers)
    ci_k = bootstrap_ci(acc_k_layers)
    ci_v = bootstrap_ci(acc_v_layers)
    ci_neg = bootstrap_ci(neg_kv_layers)
    
    print("\n" + "="*80)
    print("PHASE 1 (RE-RUN) SUMMARY: K vs V BREAKDOWN & RIGOROUS PROBING")
    print("="*80)
    print(f"K + V Target Accuracy:   Mean = {mean_kv:.4f}  [95% CI: {ci_kv[0]:.4f}, {ci_kv[1]:.4f}] | Peak = {peak_kv:.4f} (Layer {peak_layer_kv})")
    print(f"K-only Target Accuracy:  Mean = {mean_k:.4f}  [95% CI: {ci_k[0]:.4f}, {ci_k[1]:.4f}] | Peak = {peak_k:.4f} (Layer {peak_layer_k})")
    print(f"V-only Target Accuracy:  Mean = {mean_v:.4f}  [95% CI: {ci_v[0]:.4f}, {ci_v[1]:.4f}] | Peak = {peak_v:.4f} (Layer {peak_layer_v})")
    print("-" * 80)
    print(f"Filler Token Accuracy:   Mean = {mean_fil:.4f} (Locality control, true null = 0.5000)")
    print(f"Semantic Negation (K+V): Mean = {mean_neg_kv:.4f}  [95% CI: {ci_neg[0]:.4f}, {ci_neg[1]:.4f}] | Peak = {peak_neg_kv:.4f} (Layer {peak_layer_neg_kv})")
    print(f"Semantic Negation (K):   Mean = {mean_neg_k:.4f} | Peak = {peak_neg_k:.4f} (Layer {peak_layer_neg_k})")
    print(f"Semantic Negation (V):   Mean = {mean_neg_v:.4f} | Peak = {peak_neg_v:.4f} (Layer {peak_layer_neg_v})")
    print("="*80)
    
    return {
        "acc_kv_layers": acc_kv_layers,
        "acc_k_layers": acc_k_layers,
        "acc_v_layers": acc_v_layers,
        "acc_filler_layers": acc_filler_layers,
        "neg_kv_layers": neg_kv_layers,
        "neg_k_layers": neg_k_layers,
        "neg_v_layers": neg_v_layers,
        "mean_kv": mean_kv,
        "mean_k": mean_k,
        "mean_v": mean_v,
        "peak_kv": peak_kv,
        "peak_k": peak_k,
        "peak_v": peak_v,
        "peak_layer_kv": peak_layer_kv,
        "peak_layer_k": peak_layer_k,
        "peak_layer_v": peak_layer_v,
        "mean_fil": mean_fil,
        "mean_neg_kv": mean_neg_kv,
        "mean_neg_k": mean_neg_k,
        "mean_neg_v": mean_neg_v,
        "peak_neg_kv": peak_neg_kv,
        "ci_kv": ci_kv,
        "ci_k": ci_k,
        "ci_v": ci_v,
        "ci_neg": ci_neg
    }

if __name__ == "__main__":
    results = run_phase1()
