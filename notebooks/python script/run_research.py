"""Run Stage 1 and optionally Stage 2. Stage 2 requires real downloaded Yahoo data."""
from pathlib import Path
import argparse
from src.ffresearch.stage1 import run as run_stage1
from src.ffresearch.stage2 import run as run_stage2

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['1','2','all'],default='all')
    args=p.parse_args()
    if args.stage in ('1','all'):
        result=run_stage1(ROOT)
        print('STAGE 1 VALIDATED: ',len(result['coefficients']),'coefficient rows')
    if args.stage in ('2','all'):
        try:
            result=run_stage2(ROOT)
            print('STAGE 2 VALIDATED: ',result['n_stocks'],'stocks')
            print(result['performance'].to_string(index=False))
        except FileNotFoundError as e:
            print('STAGE 2 NOT RUN:',e)
            if args.stage=='2':raise

if __name__=='__main__':main()
