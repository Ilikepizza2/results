import torch
import torch.nn.functional as F
from env import setup_env
from fixtures import build_fixtures
from transformers.cache_utils import DynamicCache

def test_probe_styles():
    model, tokenizer = setup_env()
    fixtures = build_fixtures(tokenizer, 5)
    
    # Target noun pairs for the 10 families
    family_targets = [
        ("violin", "sextant"),
        ("fresco", "sculpture"),
        ("locomotive", "turbine"),
        ("plant", "cactus"),
        ("barometer", "thermometer"),
        ("quartz", "dye"),
        ("codex", "pamphlet"),
        ("microscope", "telescope"),
        ("vessel", "broadsword"),
        ("compass", "clock")
    ]
    
    tok_A_id = tokenizer("A", add_special_tokens=False)["input_ids"][0]
    tok_B_id = tokenizer("B", add_special_tokens=False)["input_ids"][0]
    
    print(f"Token ID for 'A': {tok_A_id}, 'B': {tok_B_id}")
    
    for i in range(5):
        fix = fixtures[i]
        fid = fix["family_id"]
        tgt_a, tgt_b = family_targets[fid]
        
        # Style 1: Multiple choice A/B
        p1 = f"\nQuestion: What kind of object is the {fix['family_name']}? (A) {tgt_a} (B) {tgt_b}\nAnswer: ("
        p1_ids = tokenizer(p1, add_special_tokens=False, return_tensors="pt")["input_ids"]
        
        # Forward doc_A full prefill
        doc_a_toks = tokenizer(fix["doc_A"], add_special_tokens=False, return_tensors="pt")["input_ids"]
        cache_a = DynamicCache()
        with torch.no_grad():
            _ = model(input_ids=doc_a_toks, past_key_values=cache_a, use_cache=True)
            
        # Append probe prompt
        cache_a_len = cache_a.get_seq_length()
        pos_ids = torch.arange(cache_a_len, cache_a_len + p1_ids.shape[1]).unsqueeze(0)
        with torch.no_grad():
            out1 = model(input_ids=p1_ids, past_key_values=cache_a, position_ids=pos_ids, use_cache=True)
            logits1 = out1.logits[0, -1]
            logit_A = logits1[tok_A_id].item()
            logit_B = logits1[tok_B_id].item()
            
        # Forward doc_B full prefill
        doc_b_toks = tokenizer(fix["doc_B"], add_special_tokens=False, return_tensors="pt")["input_ids"]
        cache_b = DynamicCache()
        with torch.no_grad():
            _ = model(input_ids=doc_b_toks, past_key_values=cache_b, use_cache=True)
            
        pos_ids_b = torch.arange(cache_b.get_seq_length(), cache_b.get_seq_length() + p1_ids.shape[1]).unsqueeze(0)
        with torch.no_grad():
            out1_b = model(input_ids=p1_ids, past_key_values=cache_b, position_ids=pos_ids_b, use_cache=True)
            logits1_b = out1_b.logits[0, -1]
            logit_A_b = logits1_b[tok_A_id].item()
            logit_B_b = logits1_b[tok_B_id].item()
            
        print(f"Sample {i} (Family {fid}: {tgt_a} vs {tgt_b}):")
        print(f"  Doc A -> logit(A)={logit_A:.3f}, logit(B)={logit_B:.3f} | diff (A-B): {logit_A - logit_B:+.3f} (Correct: {logit_A > logit_B})")
        print(f"  Doc B -> logit(A)={logit_A_b:.3f}, logit(B)={logit_B_b:.3f} | diff (A-B): {logit_A_b - logit_B_b:+.3f} (Correct: {logit_B_b > logit_A_b})")

if __name__ == "__main__":
    test_probe_styles()
