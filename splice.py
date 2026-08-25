import torch
import torch.nn.functional as F
from typing import Dict, Tuple, List, Optional
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

# Global cache for RoPE cos and sin tables per (device, dtype, seq_len)
_ROPE_CACHE = {}

def get_rope_cos_sin(model, seq_len: int, device: torch.device):
    key = (str(device), seq_len)
    if key not in _ROPE_CACHE:
        pos_ids = torch.arange(0, seq_len, dtype=torch.long, device=device).unsqueeze(0)
        dummy_states = torch.zeros(1, seq_len, model.config.hidden_size, device=device)
        cos, sin = model.model.rotary_emb(dummy_states, pos_ids)
        _ROPE_CACHE[key] = (cos, sin)
    return _ROPE_CACHE[key]

def build_cache_from_pre_rope(model, kv_dict: Dict[int, Tuple[torch.Tensor, torch.Tensor]], seq_len: int) -> DynamicCache:
    """
    Constructs a DynamicCache from pre-RoPE K and V tensors.
    Applies RoPE rotary position embeddings for exact positions 0..seq_len-1.
    kv_dict[l]: (K, V) where K, V have shape (num_kv_heads, seq_len, head_dim) or (1, num_kv_heads, seq_len, head_dim).
    """
    cache = DynamicCache()
    num_layers = model.config.num_hidden_layers
    device = model.device
    
    cos, sin = get_rope_cos_sin(model, seq_len, device)
    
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

def compute_ref_logits(model, ref_cache: DynamicCache, continuation_ids: torch.Tensor, ref_start_pos: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precomputes p_ref and log_p_ref once per reference cache and continuation sequence.
    """
    device = model.device
    cont_ids = continuation_ids.to(device)
    if cont_ids.dim() == 1:
        cont_ids = cont_ids.unsqueeze(0)
    num_cont_tokens = cont_ids.shape[1]
    
    if ref_start_pos is None:
        ref_start = ref_cache.get_seq_length()
    else:
        ref_start = ref_start_pos
        
    pos_ids_ref = torch.arange(ref_start, ref_start + num_cont_tokens, dtype=torch.long, device=device).unsqueeze(0)
    temp_ref = DynamicCache()
    for l in range(len(ref_cache.layers)):
        temp_ref.update(ref_cache.layers[l].keys.clone(), ref_cache.layers[l].values.clone(), l)
        
    with torch.no_grad():
        out_ref = model(input_ids=cont_ids, past_key_values=temp_ref, position_ids=pos_ids_ref, use_cache=True)
        logits_ref = out_ref.logits
        
    p_ref = F.softmax(logits_ref, dim=-1)
    log_p_ref = F.log_softmax(logits_ref, dim=-1)
    return p_ref, log_p_ref

def compute_candidate_kl_from_ref(
    model,
    p_ref: torch.Tensor,
    log_p_ref: torch.Tensor,
    candidate_cache: DynamicCache,
    continuation_ids: torch.Tensor,
    cand_start_pos: Optional[int] = None
) -> float:
    """
    Fast candidate evaluation: 1 forward pass on candidate cache against precomputed reference distributions.
    """
    device = model.device
    cont_ids = continuation_ids.to(device)
    if cont_ids.dim() == 1:
        cont_ids = cont_ids.unsqueeze(0)
    num_cont_tokens = cont_ids.shape[1]
    
    if cand_start_pos is None:
        cand_start = candidate_cache.get_seq_length()
    else:
        cand_start = cand_start_pos
        
    pos_ids_cand = torch.arange(cand_start, cand_start + num_cont_tokens, dtype=torch.long, device=device).unsqueeze(0)
    temp_cand = DynamicCache()
    for l in range(len(candidate_cache.layers)):
        temp_cand.update(candidate_cache.layers[l].keys.clone(), candidate_cache.layers[l].values.clone(), l)
        
    with torch.no_grad():
        out_cand = model(input_ids=cont_ids, past_key_values=temp_cand, position_ids=pos_ids_cand, use_cache=True)
        logits_cand = out_cand.logits
        
    log_p_cand = F.log_softmax(logits_cand, dim=-1)
    kl = (p_ref * (log_p_ref - log_p_cand)).sum(dim=-1).mean()
    return float(kl.item())

def compute_continuation_kl_divergence(
    model, 
    ref_cache: DynamicCache, 
    candidate_cache: DynamicCache, 
    continuation_ids: torch.Tensor,
    ref_start_pos: Optional[int] = None,
    cand_start_pos: Optional[int] = None
) -> float:
    """
    Standard teacher-forced KL divergence D_KL(P_ref || P_cand).
    """
    p_ref, log_p_ref = compute_ref_logits(model, ref_cache, continuation_ids, ref_start_pos)
    return compute_candidate_kl_from_ref(model, p_ref, log_p_ref, candidate_cache, continuation_ids, cand_start_pos)

def evaluate_task_probe_logit_diff(
    model,
    tokenizer,
    cache: DynamicCache,
    probe_prompt: str,
    choice_a_tok: int,
    choice_b_tok: int,
    start_pos_id: Optional[int] = None
) -> Tuple[float, float, float]:
    """
    Appends probe_prompt to the cache and computes logit(choice_A) and logit(choice_B) at the answer token.
    start_pos_id allows explicit positioning of the query prompt.
    Returns: (logit_A, logit_B, logit_A - logit_B)
    """
    device = model.device
    prompt_ids = tokenizer(probe_prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    
    if start_pos_id is None:
        start_pos = cache.get_seq_length()
    else:
        start_pos = start_pos_id
        
    pos_ids = torch.arange(start_pos, start_pos + prompt_ids.shape[1], dtype=torch.long, device=device).unsqueeze(0)
    
    temp_cache = DynamicCache()
    for l in range(len(cache.layers)):
        temp_cache.update(cache.layers[l].keys.clone(), cache.layers[l].values.clone(), l)
        
    with torch.no_grad():
        out = model(input_ids=prompt_ids, past_key_values=temp_cache, position_ids=pos_ids, use_cache=True)
        next_logits = out.logits[0, -1]
        
    logit_a = float(next_logits[choice_a_tok].item())
    logit_b = float(next_logits[choice_b_tok].item())
    diff = logit_a - logit_b
    return logit_a, logit_b, diff
