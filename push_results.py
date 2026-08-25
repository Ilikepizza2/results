import subprocess
import os

def push_all_results():
    print("=" * 80, flush=True)
    print("PUSHING ALL CSV, JSON, AND SCRIPT FILES TO GITHUB", flush=True)
    print("=" * 80, flush=True)
    
    subprocess.run(["git", "add", "results/", "*.py", ".gitignore"], check=True)
    try:
        subprocess.run(["git", "commit", "-m", "Add complete experimental CSV and JSON outputs (E0-E16)"], check=True)
    except Exception as e:
        print(f"Commit status: {e}", flush=True)
        
    res = subprocess.run(["git", "push", "origin", "master"], capture_output=True, text=True)
    print(res.stdout, flush=True)
    print(res.stderr, flush=True)
    if res.returncode == 0:
        print("Successfully pushed all CSV/JSON and code files to GitHub!", flush=True)
    else:
        print(f"Push exited with code {res.returncode}", flush=True)

if __name__ == "__main__":
    push_all_results()
