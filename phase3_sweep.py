import os
import time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

from env import setup_env
from fixtures import build_fixtures
from capture import capture_kv_from_ids
from splice import build_cache_from_pre_rope, compute_continuation_kl_divergence, evaluate_task_probe_logit_diff

def run_phase3(num_samples: int = 50):
    print("==================================================")
    print("PHASE 3 (REVISED): Multi-Pass Prefix Sweep (Informative & Non-Leaking)")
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
    
    variant_names = [
        "[D ; D] (Full Document Repetition)",
        "[Disambiguating Summary ; D] (Fact-Conveying, Non-Leaking)",
        "[Generic Summary ; D] (Topic-Only Summary)",
        "[No Prefix ; D] (Single-Pass Baseline)"
    ]
    
    pair_groups = np.array(list(range(num_samples)) + list(range(num_samples)), dtype=np.int32)
    labels = np.array([0] * num_samples + [1] * num_samples, dtype=np.int32)
    
    results = {}
    
    for v_idx, v_name in enumerate(variant_names):
        print(f"\n--- Evaluating Variant {v_idx+1}: {v_name} ---")
        features_target = {l: np.zeros((num_samples * 2, 512), dtype=np.float32) for l in range(num_layers)}
        kl_divergences = []
        task_accuracies = []
        
        t0 = time.time()
        for i in range(num_samples):
            if (i + 1) % 25 == 0 or i == 0:
                print(f"  Variant {v_idx+1}: sample {i+1}/{num_samples}... (elapsed: {time.time() - t0:.1f}s)")
                
            fix = fixtures[i]
            doc_a = fix["doc_A"]
            doc_b = fix["doc_B"]
            t_idx = fix["target_idx"]
            probe_prompt = fix["probe_prompt"]
            
            toks_a = tokenizer(doc_a, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
            toks_b = tokenizer(doc_b, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
            N = toks_a.shape[1]
            
            # Native reference cache for doc A
            cache_ref = DynamicCache()
            with torch.no_grad():
                _ = model(input_ids=toks_a, past_key_values=cache_ref, use_cache=True)
                
            if v_idx == 0:
                pfx_a = toks_a
                pfx_b = toks_b
            elif v_idx == 1:
                # Fact-conveying disambiguating summary (contains no choice nouns verbatim)
                pfx_a = tokenizer(fix["summary_A"], add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
                pfx_b = tokenizer(fix["summary_B"], add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
            elif v_idx == 2:
                # Generic topic summary (same for A and B)
                pfx_a = tokenizer(fix["generic_summary"], add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
                pfx_b = tokenizer(fix["generic_summary"], add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
            elif v_idx == 3:
                # No prefix (Single pass)
                pfx_a = torch.empty((1, 0), dtype=torch.long, device=device)
                pfx_b = torch.empty((1, 0), dtype=torch.long, device=device)
                
            pfx_len_a = pfx_a.shape[1]
            pfx_len_b = pfx_b.shape[1]
            
            if pfx_len_a > 0:
                input_v_a = torch.cat([pfx_a, toks_a], dim=1)
                input_v_b = torch.cat([pfx_b, toks_b], dim=1)
            else:
                input_v_a = toks_a
                input_v_b = toks_b
                
            kv_v_a = capture_kv_from_ids(model, input_v_a)
            kv_v_b = capture_kv_from_ids(model, input_v_b)
            
            target_pos_a = pfx_len_a + t_idx
            target_pos_b = pfx_len_b + t_idx
            
            for l in range(num_layers):
                ka, va = kv_v_a[l]
                kb, vb = kv_v_b[l]
                
                feat_a = np.concatenate([ka[:, target_pos_a, :].reshape(-1).numpy(), va[:, target_pos_a, :].reshape(-1).numpy()])
                feat_b = np.concatenate([kb[:, target_pos_b, :].reshape(-1).numpy(), vb[:, target_pos_b, :].reshape(-1).numpy()])
                
                features_target[l][i] = feat_a
                features_target[l][num_samples + i] = feat_b
                
            # Spliced second-pass cache
            kv_second_pass = {}
            for l in range(num_layers):
                ka, va = kv_v_a[l]
                k_d2 = ka[:, pfx_len_a : pfx_len_a + N, :]
                v_d2 = va[:, pfx_len_a : pfx_len_a + N, :]
                kv_second_pass[l] = (k_d2, v_d2)
            cache_second_pass = build_cache_from_pre_rope(model, kv_second_pass, N)
            
            kl_v = compute_continuation_kl_divergence(model, cache_ref, cache_second_pass, cont_toks)
            kl_divergences.append(kl_v)
            
            _, _, diff_v = evaluate_task_probe_logit_diff(model, tokenizer, cache_second_pass, probe_prompt, tok_A_id, tok_B_id)
            task_accuracies.append(diff_v > 0)
            
        # Standardized group-split probe accuracy
        seeds = [42, 123, 456, 789, 999]
        acc_per_layer = []
        acc_k_per_layer = []
        acc_v_per_layer = []
        
        for l in range(num_layers):
            X_all = features_target[l]
            X_k = X_all[:, :256]
            X_v = X_all[:, 256:]
            
            accs, accs_k, accs_v = [], [], []
            for s in seeds:
                gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=s)
                tr_idx, te_idx = next(gss.split(X_all, labels, groups=pair_groups))
                
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
                clf.fit(X_all[tr_idx], labels[tr_idx])
                accs.append(clf.score(X_all[te_idx], labels[te_idx]))
                
                clf_k = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
                clf_k.fit(X_k[tr_idx], labels[tr_idx])
                accs_k.append(clf_k.score(X_k[te_idx], labels[te_idx]))
                
                clf_v = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
                clf_v.fit(X_v[tr_idx], labels[tr_idx])
                accs_v.append(clf_v.score(X_v[te_idx], labels[te_idx]))
                
            acc_per_layer.append(np.mean(accs))
            acc_k_per_layer.append(np.mean(accs_k))
            acc_v_per_layer.append(np.mean(accs_v))
            
        mean_probe_acc = float(np.mean(acc_per_layer))
        peak_probe_acc = float(np.max(acc_per_layer))
        mean_k_acc = float(np.mean(acc_k_per_layer))
        mean_v_acc = float(np.mean(acc_v_per_layer))
        mean_kl = float(np.mean(kl_divergences))
        mean_task_acc = float(np.mean(task_accuracies))
        
        results[v_name] = {
            "mean_probe_acc": mean_probe_acc,
            "peak_probe_acc": peak_probe_acc,
            "mean_k_acc": mean_k_acc,
            "mean_v_acc": mean_v_acc,
            "mean_kl": mean_kl,
            "mean_task_acc": mean_task_acc
        }
        print(f"Variant '{v_name}' -> Group Probe: {mean_probe_acc:.4f} (Peak: {peak_probe_acc:.4f} | K: {mean_k_acc:.4f}, V: {mean_v_acc:.4f}) | Mean KL: {mean_kl:.5f} | Task Acc: {mean_task_acc*100:.1f}%")
        
    print("\n" + "="*85)
    print("PHASE 3 (REVISED): PREFIX VARIANT SWEEP SUMMARY TABLE")
    print("="*85)
    print(f"{'Variant':<48} | {'Probe Acc':<10} | {'Peak Acc':<10} | {'KL Div':<10} | {'Task Acc':<10}")
    print("-" * 85)
    for name, m in results.items():
        print(f"{name:<48} | {m['mean_probe_acc']:<10.4f} | {m['peak_probe_acc']:<10.4f} | {m['mean_kl']:<10.5f} | {m['mean_task_acc']*100:<9.1f}%")
    print("="*85)
    return results

if __name__ == "__main__":
    run_phase3(50)
