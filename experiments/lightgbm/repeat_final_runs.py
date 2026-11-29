import subprocess

for run in range(4):
    print(f"\n Regression run {run + 2}/5\n")

    subprocess.run(["python", 
                "finetune.py", 
                "model=morgan_rdkit_lgbm", 
                "task=regression", 
                "model.params.learning_rate=0.01",
                "model.params.num_leaves=10",
                "model.params.n_estimators=5000", 
                "model.params.reg_lambda=0"], 
                check=True)
    
    print(f"\n Classification run {run + 2}/5\n")

    subprocess.run(["python", 
                "finetune.py", 
                "model=morgan_rdkit_lgbm", 
                "task=classification", 
                "model.params.learning_rate=0.30",
                "model.params.num_leaves=2",
                "model.params.n_estimators=5000", 
                "model.params.reg_lambda=0"], 
                check=True)