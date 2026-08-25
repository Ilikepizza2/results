import numpy as np
import scipy.stats as stats
import torch
from transformers.cache_utils import DynamicCache

from env import setup_env
from fixtures import build_fixtures
from capture import capture_kv_from_ids

def test_diagnostics():
    model, tokenizer = setup_env()
    fixtures = build_fixtures(tokenizer, 20)
    device = model.device
    num_layers = model.config.num_hidden_layers
    
    print("=== RUNNING REVIEW VERIFICATION DIAGNOSTICS ===")
    
    post_rope_deltas = []
    pre_rope_deltas = []
    chunk_indices = []
    
    for i in range(20):
        fix = fixtures[i]
        doc_a = fix["doc_A"]
        split_pos = fix["split_pos"]
        
        toks_doc = tokenizer(doc_a, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        toks_c1 = toks_doc[:, :split_pos]
        toks_c2 = toks_doc[:, split_pos:]
        N_c1 = toks_c1.shape[1]
        N_c2 = toks_c2.shape[1]
        
        # Post-RoPE caches (old Phase 4 way)
        cache_full = DynamicCache()
        with torch.no_grad():
            _ = model(input_ids=toks_doc, past_key_values=cache_full, use_cache=True)
            
        cache_c2_iso = DynamicCache()
        with torch.no_grad():
            _ = model(input_ids=toks_c2, past_key_values=cache_c2_iso, use_cache=True)
            
        # Pre-RoPE captures
        kv_full_pre = capture_kv_from_ids(model, toks_doc)
        kv_c2_iso_pre = capture_kv_from_ids(model, toks_c2)
        
        for t in range(N_c2):
            post_diffs = []
            pre_diffs = []
            for l in range(num_layers):
                # Post-RoPE
                k_iso = cache_c2_iso.layers[l].keys[0, :, t, :] # (2, 128)
                v_iso = cache_c2_iso.layers[l].values[0, :, t, :]
                k_full = cache_full.layers[l].keys[0, :, N_c1 + t, :]
                v_full = cache_full.layers[l].values[0, :, N_c1 + t, :]
                
                kv_iso = torch.cat([k_iso, v_iso], dim=-1)
                kv_full = torch.cat([k_full, v_full], dim=-1)
                post_diffs.append(torch.norm(kv_iso - kv_full, p=2).item() / (torch.norm(kv_full, p=2).item() + 1e-8))
                
                # Pre-RoPE
                k_iso_p = kv_c2_iso_pre[l][0][:, t, :] # (2, 128)
                v_iso_p = kv_c2_iso_pre[l][1][:, t, :]
                k_full_p = kv_full_pre[l][0][:, N_c1 + t, :]
                v_full_p = kv_full_pre[l][1][:, N_c1 + t, :]
                
                kv_iso_p = torch.cat([k_iso_p, v_iso_p], dim=-1)
                kv_full_p = torch.cat([k_full_p, v_full_p], dim=-1)
                pre_diffs.append(torch.norm(kv_iso_p - kv_full_p, p=2).item() / (torch.norm(kv_full_p, p=2).item() + 1e-8))
                
            post_rope_deltas.append(np.mean(post_diffs))
            pre_rope_deltas.append(np.mean(pre_diffs))
            chunk_indices.append(t)
            
    rho_post_t, p_post_t = stats.spearmanr(post_rope_deltas, chunk_indices)
    rho_pre_t, p_pre_t = stats.spearmanr(pre_rope_deltas, chunk_indices)
    
    print(f"Mean OLD Post-RoPE Delta: {np.mean(post_rope_deltas):.4f}")
    print(f"Mean Pre-RoPE Delta:      {np.mean(pre_rope_deltas):.4f}")
    print(f"Spearman(OLD Post-RoPE delta, chunk index t): rho = {rho_post_t:.4f} (p = {p_post_t:.4e})")
    print(f"Spearman(Pre-RoPE delta, chunk index t):     rho = {rho_pre_t:.4f} (p = {p_pre_t:.4e})")
    
if __name__ == "__main__":
    test_diagnostics()
