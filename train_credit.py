"""New proposals require Qwen. Use replay_credit.py to verify published results offline."""
from pathlib import Path
import argparse
from src.credit import generate
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('fresh_run/credit'))
    p.add_argument('--resume',action='store_true')
    p.add_argument('--grammar',action='store_true')
    a=p.parse_args()
    if not a.model_dir.is_dir():p.error('local model missing')
    if (a.out/'frozen.json').exists() or ((a.out/'rounds').exists() and not a.resume):p.error('select empty output or resume a partial run')
    generate(a.out,a.model_dir,grammar=a.grammar)
