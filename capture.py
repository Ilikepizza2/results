import torch
from typing import Dict, Tuple

def capture_kv_from_ids(model, input_ids: torch.Tensor) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Runs forward pass on input_ids and captures pre-RoPE K and V tensors from self_attn.k_proj and v_proj.
    Returns: dict[layer_idx] -> (K, V) where each tensor has shape (num_kv_heads, seq_len, head_dim).
    """
    seq_len = input_ids.shape[1]
    num_layers = model.config.num_hidden_layers
    num_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // model.config.num_attention_heads

    captured = {}
    handles = []

    def make_k_hook(layer_idx):
        def hook(module, inp, out):
            k = out[0].view(seq_len, num_kv_heads, head_dim).transpose(0, 1).detach().cpu()
            if layer_idx not in captured:
                captured[layer_idx] = [None, None]
            captured[layer_idx][0] = k
        return hook

    def make_v_hook(layer_idx):
        def hook(module, inp, out):
            v = out[0].view(seq_len, num_kv_heads, head_dim).transpose(0, 1).detach().cpu()
            if layer_idx not in captured:
                captured[layer_idx] = [None, None]
            captured[layer_idx][1] = v
        return hook

    for i in range(num_layers):
        attn = model.model.layers[i].self_attn
        handles.append(attn.k_proj.register_forward_hook(make_k_hook(i)))
        handles.append(attn.v_proj.register_forward_hook(make_v_hook(i)))

    try:
        with torch.no_grad():
            _ = model(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return {i: (captured[i][0], captured[i][1]) for i in range(num_layers)}

def capture_kv(model, tokenizer, text: str, device: str = "cpu") -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    inputs = tokenizer(text, return_tensors="pt").to(device)
    return capture_kv_from_ids(model, inputs.input_ids)

def capture_kv_and_attn_from_ids(model, input_ids: torch.Tensor):
    seq_len = input_ids.shape[1]
    num_layers = model.config.num_hidden_layers
    num_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // model.config.num_attention_heads

    captured = {}
    handles = []

    def make_k_hook(layer_idx):
        def hook(module, inp, out):
            k = out[0].view(seq_len, num_kv_heads, head_dim).transpose(0, 1).detach().cpu()
            if layer_idx not in captured:
                captured[layer_idx] = [None, None]
            captured[layer_idx][0] = k
        return hook

    def make_v_hook(layer_idx):
        def hook(module, inp, out):
            v = out[0].view(seq_len, num_kv_heads, head_dim).transpose(0, 1).detach().cpu()
            if layer_idx not in captured:
                captured[layer_idx] = [None, None]
            captured[layer_idx][1] = v
        return hook

    for i in range(num_layers):
        attn = model.model.layers[i].self_attn
        handles.append(attn.k_proj.register_forward_hook(make_k_hook(i)))
        handles.append(attn.v_proj.register_forward_hook(make_v_hook(i)))

    try:
        with torch.no_grad():
            outputs = model(input_ids=input_ids, use_cache=False, output_attentions=True)
    finally:
        for h in handles:
            h.remove()

    kv_dict = {i: (captured[i][0], captured[i][1]) for i in range(num_layers)}
    return kv_dict, outputs.attentions
