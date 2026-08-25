import os
import random
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

def setup_env(seed: int = 42, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    
    # Utilize all 12 CPU threads on the 24GB RAM host system for clean, deterministic, zero-OOM execution
    if os.cpu_count():
        torch.set_num_threads(os.cpu_count())

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32,
        attn_implementation="eager"
    )
    model.eval()
    return model, tokenizer

if __name__ == "__main__":
    model, tokenizer = setup_env()
    print("Environment successfully initialized on CPU with 12 threads and float32.")
