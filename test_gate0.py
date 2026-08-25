import sys
import torch
from env import setup_env
from capture import capture_kv

def main():
    print("=== Testing Phase 0 / Gate 0 ===")
    model, tokenizer = setup_env()
    
    sample_text = (
        "The development of modern scientific instrumentation in the nineteenth century "
        "transformed observational astronomy, navigation, and physical measurements. "
        "Precision brass components, achromatic optical lenses, and vernier scales enabled "
        "researchers to achieve unprecedented accuracy in terrestrial and celestial surveys. "
        "During this era, prominent workshops in London, Paris, and Munich produced exquisite "
        "theodolites, sextants, chronometers, and spectrometers. These tools were deployed on "
        "major maritime expeditions and national geological surveys across multiple continents. "
        "The preservation of these historical artifacts in museum archives provides vital "
        "material evidence for historians studying the evolution of experimental techniques, "
        "metallurgy, precision manufacturing, and the institutionalization of empirical science. "
        "Curators and conservators employ specialized spectroscopic and radiographic methods "
        "to document deterioration mechanisms and authenticity without invasive sampling. "
        "Furthermore, comparative analysis of serial numbers, maker hallmarks, and engraving styles "
        "clarifies provenance and workshop trade networks throughout Western Europe."
    )
    tokens = tokenizer(sample_text, return_tensors="pt")
    if tokens.input_ids.shape[1] < 300:
        repeats = (300 // tokens.input_ids.shape[1]) + 1
        sample_text = (sample_text + " ") * repeats
        tokens = tokenizer(sample_text, return_tensors="pt")
    input_ids_300 = tokens.input_ids[:, :300]
    sample_text_300 = tokenizer.decode(input_ids_300[0], skip_special_tokens=True)
    
    actual_len = tokenizer(sample_text_300, return_tensors="pt").input_ids.shape[1]
    print(f"Sample string token count: {actual_len}")
    
    first_device = model.device
    print(f"Model primary device: {first_device}")

    print("Running capture_kv pass 1...")
    kv_pass1 = capture_kv(model, tokenizer, sample_text_300, device=first_device)
    
    print("Running capture_kv pass 2...")
    kv_pass2 = capture_kv(model, tokenizer, sample_text_300, device=first_device)
    
    max_diff_k = 0.0
    max_diff_v = 0.0
    
    for layer in range(model.config.num_hidden_layers):
        k1, v1 = kv_pass1[layer]
        k2, v2 = kv_pass2[layer]
        
        diff_k = torch.max(torch.abs(k1.cpu() - k2.cpu())).item()
        diff_v = torch.max(torch.abs(v1.cpu() - v2.cpu())).item()
        
        max_diff_k = max(max_diff_k, diff_k)
        max_diff_v = max(max_diff_v, diff_v)
        
        assert k1.shape == (2, actual_len, 128), f"Layer {layer} K shape mismatch: {k1.shape}"
        assert v1.shape == (2, actual_len, 128), f"Layer {layer} V shape mismatch: {v1.shape}"
    
    print(f"Max absolute diff in K: {max_diff_k}")
    print(f"Max absolute diff in V: {max_diff_v}")
    
    assert max_diff_k == 0.0, f"Gate 0 failed: max_diff_k = {max_diff_k} != 0.0"
    assert max_diff_v == 0.0, f"Gate 0 failed: max_diff_v = {max_diff_v} != 0.0"
    
    print(">>> GATE 0 PASSED: Determinism verified with exact 0.0 max absolute difference! <<<")

if __name__ == "__main__":
    main()
