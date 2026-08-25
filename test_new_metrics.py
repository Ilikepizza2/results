import torch
import torch.nn.functional as F
from env import setup_env
from fixtures import build_fixtures
from capture import capture_kv_from_ids
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

def build_cache_from_pre_rope(model, kv_dict, seq_len):
    cache = DynamicCache()
    num_layers = model.config.num_hidden_layers
    device = model.device
    
    pos_ids = torch.arange(0, seq_len, dtype=torch.long, device=device).unsqueeze(0)
    dummy_states = torch.zeros(1, seq_len, model.config.hidden_size, device=device)
    cos, sin = model.model.rotary_emb(dummy_states, pos_ids)
    
    for l in range(num_layers):
        k, v = kv_dict[l]
        if k.dim() == 3:
            k = k.unsqueeze(0)
        if v.dim() == 3:
            v = v.unsqueeze(0)
        k = k.to(device)
        v = v.to(device)
        
        _, k_rope = apply_rotary_pos_emb(k, k, cos, sin)
        cache.update(k_rope, v, l)
        
    return cache

def compute_kl_divergence(model, ref_cache, cand_cache, prefix_last_tok, cont_toks):
    device = model.device
    cont_ids_raw = cont_toks.to(device)
    if cont_ids_raw.dim() == 1:
        cont_ids_raw = cont_ids_raw.unsqueeze(0)
        
    prefix_last_tensor = torch.tensor([[prefix_last_tok]], dtype=torch.long, device=device)
    eval_input_ids = torch.cat([prefix_last_tensor, cont_ids_raw], dim=1) # (1, 1 + M)
    total_eval_len = eval_input_ids.shape[1]
    
    # 1. Ref logits
    ref_len = ref_cache.get_seq_length()
    pos_ids_ref = torch.arange(ref_len - 1, ref_len - 1 + total_eval_len, dtype=torch.long, device=device).unsqueeze(0)
    temp_ref = DynamicCache()
    for l in range(len(ref_cache.layers)):
        temp_ref.update(ref_cache.layers[l].keys.clone(), ref_cache.layers[l].values.clone(), l)
        
    with torch.no_grad():
        out_ref = model(input_ids=eval_input_ids, past_key_values=temp_ref, position_ids=pos_ids_ref, use_cache=True)
        logits_ref = out_ref.logits[:, :-1, :].contiguous() # (1, M, V)
        
    # 2. Cand logits
    cand_len = cand_cache.get_seq_length()
    pos_ids_cand = torch.arange(cand_len - 1, cand_len - 1 + total_eval_len, dtype=torch.long, device=device).unsqueeze(0)
    temp_cand = DynamicCache()
    for l in range(len(cand_cache.layers)):
        temp_cand.update(cand_cache.layers[l].keys.clone(), cand_cache.layers[l].values.clone(), l)
        
    with torch.no_grad():
        out_cand = model(input_ids=eval_input_ids, past_key_values=temp_cand, position_ids=pos_ids_cand, use_cache=True)
        logits_cand = out_cand.logits[:, :-1, :].contiguous() # (1, M, V)
        
    p_ref = F.softmax(logits_ref, dim=-1)
    log_p_ref = F.log_softmax(logits_ref, dim=-1)
    log_p_cand = F.log_softmax(logits_cand, dim=-1)
    
    kl = (p_ref * (log_p_ref - log_p_cand)).sum(dim=-1).mean()
    return float(kl.item())

def test_phase2_pre_rope():
    model, tokenizer = setup_env()
    fixtures = build_fixtures(tokenizer, 10)
    device = model.device
    num_layers = model.config.num_hidden_layers
    
    cont_text = (
        " Consequently, archival curators and historical researchers examine the craftsmanship, "
        "structural preservation, and material properties of this documented specimen to understand "
        "manufacturing provenance and empirical scientific techniques across European cultural institutions."
    )
    cont_toks = tokenizer(cont_text, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :30]
    
    print("Testing Pre-RoPE Splicing & KL Divergence Metric on 10 samples:")
    
    kl_iso_list = []
    kl_dr_list = []
    kl_fp_spliced_list = []
    
    for i in range(10):
        fix = fixtures[i]
        doc_a = fix["doc_A"]
        split_pos = fix["split_pos"]
        
        toks_doc = tokenizer(doc_a, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        N_doc = toks_doc.shape[1]
        toks_c1 = toks_doc[:, :split_pos]
        toks_c2 = toks_doc[:, split_pos:]
        N_c1 = toks_c1.shape[1]
        N_c2 = toks_c2.shape[1]
        prefix_last_tok = toks_doc[0, -1].item()
        
        # 1. Native full prefill cache (Reference)
        cache_ref = DynamicCache()
        with torch.no_grad():
            _ = model(input_ids=toks_doc, past_key_values=cache_ref, use_cache=True)
            
        # 2. Pre-RoPE captures
        kv_doc = capture_kv_from_ids(model, toks_doc)
        kv_c1 = capture_kv_from_ids(model, toks_c1)
        kv_c2_iso = capture_kv_from_ids(model, toks_c2)
        
        double_toks = torch.cat([toks_doc, toks_doc], dim=1)
        kv_double = capture_kv_from_ids(model, double_toks)
        
        # Arm 1: Spliced Pre-RoPE Isolated C2
        # C1 (0..N_c1) + C2_iso (0..N_c2) assembled pre-RoPE, then rotated 0..N_doc
        kv_arm1 = {}
        for l in range(num_layers):
            k1, v1 = kv_c1[l]
            k2, v2 = kv_c2_iso[l]
            k_comb = torch.cat([k1, k2], dim=1)
            v_comb = torch.cat([v1, v2], dim=1)
            kv_arm1[l] = (k_comb, v_comb)
        cache_arm1 = build_cache_from_pre_rope(model, kv_arm1, N_doc)
        
        # Arm 2: Spliced Pre-RoPE Double-Read C2
        # C1 (0..N_c1) + Double-read second copy C2 (N_doc+N_c1..2*N_doc) assembled pre-RoPE, then rotated 0..N_doc
        kv_arm2 = {}
        for l in range(num_layers):
            k1, v1 = kv_c1[l]
            k_dr, v_dr = kv_double[l]
            k2_dr = k_dr[:, N_doc + N_c1 : 2 * N_doc, :]
            v2_dr = v_dr[:, N_doc + N_c1 : 2 * N_doc, :]
            k_comb = torch.cat([k1, k2_dr], dim=1)
            v_comb = torch.cat([v1, v2_dr], dim=1)
            kv_arm2[l] = (k_comb, v_comb)
        cache_arm2 = build_cache_from_pre_rope(model, kv_arm2, N_doc)
        
        # Arm 3: Spliced Pre-RoPE Full-doc C2 (Ceiling verification)
        kv_arm3 = {}
        for l in range(num_layers):
            k1, v1 = kv_c1[l]
            k_d, v_d = kv_doc[l]
            k2_fp = k_d[:, N_c1 : N_doc, :]
            v2_fp = v_d[:, N_c1 : N_doc, :]
            k_comb = torch.cat([k1, k2_fp], dim=1)
            v_comb = torch.cat([v1, v2_fp], dim=1)
            kv_arm3[l] = (k_comb, v_comb)
        cache_arm3 = build_cache_from_pre_rope(model, kv_arm3, N_doc)
        
        kl_iso = compute_kl_divergence(model, cache_ref, cache_arm1, prefix_last_tok, cont_toks)
        kl_dr = compute_kl_divergence(model, cache_ref, cache_arm2, prefix_last_tok, cont_toks)
        kl_ceil = compute_kl_divergence(model, cache_ref, cache_arm3, prefix_last_tok, cont_toks)
        
        kl_iso_list.append(kl_iso)
        kl_dr_list.append(kl_dr)
        kl_fp_spliced_list.append(kl_ceil)
        
        print(f"Sample {i:2d} -> KL(Iso): {kl_iso:.5f} | KL(DoubleRead): {kl_dr:.5f} | KL(Ceiling Spliced): {kl_ceil:.6f}")
        
    print(f"\nMean KL(Isolated Chunk):      {np.mean(kl_iso_list):.5f}")
    print(f"Mean KL(Double-Read Chunk):    {np.mean(kl_dr_list):.5f}")
    print(f"Mean KL(Full-Prefill Spliced): {np.mean(kl_fp_spliced_list):.8f}")

if __name__ == "__main__":
    test_phase2_pre_rope()
