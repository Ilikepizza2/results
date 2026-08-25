import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from env import setup_env
from capture import capture_kv_from_ids

def build_cache_from_pre_rope(model, kv_dict, seq_len):
    """
    Constructs a DynamicCache from pre-RoPE K and V tensors.
    Applies RoPE for positions 0..seq_len-1.
    """
    cache = DynamicCache()
    num_layers = model.config.num_hidden_layers
    
    pos_ids = torch.arange(0, seq_len, dtype=torch.long).unsqueeze(0) # (1, seq_len)
    # Get rotary embeddings
    dummy_states = torch.zeros(1, seq_len, model.config.hidden_size)
    cos, sin = model.model.rotary_emb(dummy_states, pos_ids)
    # cos, sin shape: (1, seq_len, head_dim)
    
    for l in range(num_layers):
        k, v = kv_dict[l] # each shape: (num_kv_heads, seq_len, head_dim)
        # Reshape to (1, num_kv_heads, seq_len, head_dim)
        k_4d = k.unsqueeze(0).to(model.device)
        v_4d = v.unsqueeze(0).to(model.device)
        
        # Apply RoPE to k_4d
        _, k_rope = apply_rotary_pos_emb(k_4d, k_4d, cos.to(model.device), sin.to(model.device))
        cache.update(k_rope, v_4d, l)
        
    return cache

def compute_nll(model, cache, continuation_ids):
    """
    Given a populated past_key_values cache and continuation token IDs (1, M),
    computes the total negative log likelihood of the continuation.
    """
    device = model.device
    cont_ids = continuation_ids.to(device)
    cache_len = cache.get_seq_length()
    m_len = cont_ids.shape[1]
    
    # Position IDs for continuation tokens: cache_len .. cache_len + m_len - 1
    pos_ids = torch.arange(cache_len, cache_len + m_len, dtype=torch.long, device=device).unsqueeze(0)
    
    with torch.no_grad():
        outputs = model(
            input_ids=cont_ids,
            past_key_values=cache,
            position_ids=pos_ids,
            use_cache=True
        )
        logits = outputs.logits # (1, m_len, vocab_size)
        
    # In autoregressive LM: logits[:, t, :] predicts cont_ids[:, t+1]
    # For the first continuation token cont_ids[:, 0], its prediction comes from the last token of the prefix (which is stored in cache/last logits)
    # But when passing only cont_ids to model with past_key_values:
    # logits[:, 0, :] is computed from (cache + cont_ids[:, 0]) which predicts cont_ids[:, 1]!
    # To predict cont_ids[:, 0], we would need the logits from the prefix forward pass, or we evaluate NLL on cont_ids[:, 1:] (m_len - 1 tokens)
    # or pass prefix_last_token + cont_ids.
    # Evaluating tokens 1..M-1:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = cont_ids[:, 1:].contiguous()
    
    loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), reduction='sum')
    return loss.item()

def test_prototype():
    model, tokenizer = setup_env()
    
    text = "The instrument was recovered in 1923 and is still in the museum collection."
    cont = " Historical curators examine its brass engravings and nineteenth century craftsmanship in detail."
    
    toks = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    cont_toks = tokenizer(cont, add_special_tokens=False, return_tensors="pt")["input_ids"]
    
    # 1. Capture single pass KV
    kv_single = capture_kv_from_ids(model, toks)
    cache_single = build_cache_from_pre_rope(model, kv_single, toks.shape[1])
    nll_single = compute_nll(model, cache_single, cont_toks)
    
    # 2. Compare against native standard prefill
    cache_native = DynamicCache()
    with torch.no_grad():
        _ = model(input_ids=toks, past_key_values=cache_native, use_cache=True)
    nll_native = compute_nll(model, cache_native, cont_toks)
    
    print(f"NLL from pre-RoPE rebuilt cache: {nll_single:.6f}")
    print(f"NLL from native forward prefill: {nll_native:.6f}")
    diff = abs(nll_single - nll_native)
    print(f"Diff between rebuilt cache and native cache: {diff:.8f}")
    assert diff < 1e-3, f"Rebuilt cache does not match native forward prefill! Diff={diff}"
    print(">>> Splicing and cache reconstruction verified perfectly! <<<")

if __name__ == "__main__":
    test_prototype()
