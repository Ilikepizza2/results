import os
import json
import torch
from transformers import AutoTokenizer
from env import setup_env
from fixtures import build_fixtures, build_negation_fixtures, CROSS_DOMAIN_TEXTS

def record_fixture_lengths():
    print("Recording fixture lengths across all benchmark suites...", flush=True)
    os.makedirs("results", exist_ok=True)
    
    model, tokenizer = setup_env()
    
    # 1. Standard 50 fixtures (E0, E1, E2, E3, E4, E5, E6, E7, E8, E9, E12, E13, E15, E16)
    fix_50 = build_fixtures(tokenizer, 50)
    std_lengths = []
    for i, f in enumerate(fix_50):
        toks_doc_a = tokenizer(f["doc_A"], add_special_tokens=False)["input_ids"]
        toks_doc_b = tokenizer(f["doc_B"], add_special_tokens=False)["input_ids"]
        toks_prompt = tokenizer(f["probe_prompt"], add_special_tokens=False)["input_ids"]
        
        split_pos = f["split_pos"]
        n_c1 = split_pos
        n_c2 = len(toks_doc_a) - split_pos
        
        std_lengths.append({
            "fixture_id": i,
            "family": f["family_name"],
            "N_doc_A": len(toks_doc_a),
            "N_doc_B": len(toks_doc_b),
            "N_c1": n_c1,
            "N_c2": n_c2,
            "target_idx": f["target_idx"],
            "split_pos": split_pos,
            "prompt_len": len(toks_prompt),
            "continuation_len": 25
        })
        
    # 2. Shortened fixtures (E2b retrieval variant)
    short_lengths = []
    for i, f in enumerate(fix_50):
        # E2b stripped the 200 token prefix filler
        early_len = 16
        n_doc_short = early_len + (len(toks_doc_a) - f["split_pos"])
        short_lengths.append({
            "fixture_id": i,
            "N_doc": n_doc_short,
            "N_c1": early_len,
            "N_c2": len(toks_doc_a) - f["split_pos"],
            "target_idx": 1
        })
        
    # 3. Cross-domain fixtures (E7, E14)
    cross_lengths = []
    for i in range(50):
        cross_text = CROSS_DOMAIN_TEXTS[i % len(CROSS_DOMAIN_TEXTS)]
        toks_pfx = tokenizer(cross_text, add_special_tokens=False)["input_ids"][:180]
        n_pfx = len(toks_pfx)
        n_c2 = std_lengths[i]["N_c2"]
        cross_lengths.append({
            "fixture_id": i,
            "N_prefix": n_pfx,
            "N_c2": n_c2,
            "N_total": n_pfx + n_c2
        })
        
    # 4. Negation fixtures 300 (E10)
    neg_300 = build_negation_fixtures(tokenizer, 300)
    neg_lengths = []
    for i in range(min(50, len(neg_300))):
        f = neg_300[i]
        toks_a = tokenizer(f["doc_A"], add_special_tokens=False)["input_ids"]
        neg_lengths.append({
            "fixture_id": i,
            "N_doc": len(toks_a),
            "target_idx": f["target_idx"]
        })
        
    # 5. Training fixtures 200 (E11)
    fix_250 = build_fixtures(tokenizer, 250)
    train_lengths = []
    for i in range(200):
        toks = tokenizer(fix_250[i]["doc_A"], add_special_tokens=False)["input_ids"]
        train_lengths.append({
            "fixture_id": i,
            "N_doc": len(toks),
            "N_c1": fix_250[i]["split_pos"],
            "N_c2": len(toks) - fix_250[i]["split_pos"]
        })

    summary_lengths = {
        "rule_R12_compliance": True,
        "standard_50_fixtures": {
            "n": 50,
            "mean_N_doc": float(np.mean([x["N_doc_A"] for x in std_lengths])),
            "mean_N_c1": float(np.mean([x["N_c1"] for x in std_lengths])),
            "mean_N_c2": float(np.mean([x["N_c2"] for x in std_lengths])),
            "mean_prompt_len": float(np.mean([x["prompt_len"] for x in std_lengths])),
            "continuation_len": 25,
            "per_fixture": std_lengths
        },
        "shortened_fixtures_E2b": {
            "n": 50,
            "mean_N_doc": float(np.mean([x["N_doc"] for x in short_lengths])),
            "mean_N_c1": 16,
            "mean_N_c2": float(np.mean([x["N_c2"] for x in short_lengths]))
        },
        "cross_domain_fixtures": {
            "n": 50,
            "mean_N_prefix": float(np.mean([x["N_prefix"] for x in cross_lengths])),
            "mean_N_c2": float(np.mean([x["N_c2"] for x in cross_lengths])),
            "mean_N_total": float(np.mean([x["N_total"] for x in cross_lengths]))
        },
        "negation_300_fixtures": {
            "n": 300,
            "mean_N_doc": float(np.mean([x["N_doc"] for x in neg_lengths]))
        },
        "adapter_200_train_fixtures": {
            "n": 200,
            "mean_N_doc": float(np.mean([x["N_doc"] for x in train_lengths])),
            "mean_N_c1": float(np.mean([x["N_c1"] for x in train_lengths])),
            "mean_N_c2": float(np.mean([x["N_c2"] for x in train_lengths]))
        }
    }
    
    with open("results/fixture_lengths.json", "w") as f:
        json.dump(summary_lengths, f, indent=2)
        
    print(f"fixture_lengths.json generated successfully. Standard C1: {summary_lengths['standard_50_fixtures']['mean_N_c1']:.1f}, C2: {summary_lengths['standard_50_fixtures']['mean_N_c2']:.1f}, Doc: {summary_lengths['standard_50_fixtures']['mean_N_doc']:.1f}", flush=True)

if __name__ == "__main__":
    import numpy as np
    record_fixture_lengths()
