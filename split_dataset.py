import random, shutil, os
from pathlib import Path

def split(source_dir='dataset/source', output_base='dataset', train_p=0.7, val_p=0.15, seed=42):
    random.seed(seed)
    src = Path(source_dir)
    cats = [p.name for p in src.iterdir() if p.is_dir()]
    for d in ['train','val','test']:
        for c in cats:
            (Path(output_base)/d/c).mkdir(parents=True, exist_ok=True)
    for c in cats:
        files = [f for f in (src/c).iterdir() if f.suffix.lower() in ('.jpg','.jpeg','.png')]
        random.shuffle(files)
        n = len(files)
        t = int(n * train_p)
        v = int(n * (train_p + val_p))
        for i,f in enumerate(files):
            if i < t:
                dst = Path(output_base)/'train'/c/f.name
            elif i < v:
                dst = Path(output_base)/'val'/c/f.name
            else:
                dst = Path(output_base)/'test'/c/f.name
            shutil.copy(f, dst)
    for d in ['train','val','test']:
        print(d, {c: len(list((Path(output_base)/d/c).glob('*'))) for c in cats})

if __name__ == '__main__':
    split()
