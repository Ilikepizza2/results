import torch
from env import setup_env
from fixtures import CONTRAST_TEMPLATES

def check_tokens():
    model, tokenizer = setup_env()
    print("Testing tokenization for probe targets across all 10 families:")
    
    for fid, tmpl in enumerate(CONTRAST_TEMPLATES):
        print(f"\n--- Family {fid}: {tmpl['family']} (entity: '{tmpl['entity_word']}') ---")
        print(f"  Late A: {tmpl['late_A']}")
        print(f"  Late B: {tmpl['late_B']}")
        
        # Test prompt
        prompt = f" Question: what kind of object is the {tmpl['entity_word']}? Answer:"
        p_toks = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        print(f"  Prompt: '{prompt}' ({len(p_toks)} tokens)")
        
        # Let's check single-token target words
        # e.g., " violin" vs " sextant", " fresco" vs " sculpture", etc.
        words_A = [" violin", "violin", " fresco", "fresco", " steam", "steam", " locomotive", " plant", "plant", " barometer", "barometer", " quartz", "quartz", " codex", "codex", " microscope", "microscope", " vessel", "vessel", " porcelain", " compass", "compass"]
        words_B = [" sextant", "sextant", " bronze", "bronze", " sculpture", " turbine", "turbine", " cactus", "cactus", " thermometer", "thermometer", " dye", "dye", " pamphlet", "pamphlet", " telescope", "telescope", " sword", "broadsword", " clock", "clock"]
        
        # Let's find the primary noun tokens in late_A and late_B
        toks_a = tokenizer(tmpl["late_A"], add_special_tokens=False)["input_ids"]
        toks_b = tokenizer(tmpl["late_B"], add_special_tokens=False)["input_ids"]
        print("  Tokens late_A:", [tokenizer.decode([t]) for t in toks_a])
        print("  Tokens late_B:", [tokenizer.decode([t]) for t in toks_b])

if __name__ == "__main__":
    check_tokens()
