"""Full reproduction. Default: audit and regenerate figures from the trained models."""
from pathlib import Path
import os,sys,subprocess
root=Path(__file__).resolve().parent
def execute(file,rep=1):
    subprocess.run([sys.executable,str(root/file)],cwd=root,env={**os.environ,'CONCRETE_REPEAT':str(rep)},check=True)
if __name__=='__main__':
    if '--retrain' in sys.argv:
        for rep in (1,2):
            execute('folds.py',rep)
            execute('solvers.py',rep)
            execute('train.py',rep)
            execute('evaluate.py',rep)
    elif '--reevaluate' in sys.argv:
        for rep in (1,2):execute('evaluate.py',rep)
    execute('audit.py')
    execute('plots.py')
    execute('handoff.py')
