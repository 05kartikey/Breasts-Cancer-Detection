"""
Complete pipeline runner
"""

import subprocess
import sys
import os

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR  = os.path.join(ROOT_DIR, 'src')

def run(script_name, label):
    print(f"\n  {label}")
    result = subprocess.run(
        [sys.executable, os.path.join(SRC_DIR, script_name)],
        cwd=ROOT_DIR
    )
    if result.returncode != 0:
        print(f"\n[ERROR] {script_name} failed. Stopping.")
        sys.exit(1)

if __name__ == "__main__":
    print("Breast Cancer Detection - Full Pipeline")

    if input("\nProceed? (y/n): ").strip().lower() != 'y':
        sys.exit(0)

    run('train.py',    'STEP 1: Train Model')
    run('evaluate.py', 'STEP 2: Evaluate Model')
    run('explain.py',  'STEP 3: SHAP Explanations')

    print("\nPipeline complete.")
    print("  Model   -> models/breast_cancer_model.pt")
    print("  Results -> results/*.png")
