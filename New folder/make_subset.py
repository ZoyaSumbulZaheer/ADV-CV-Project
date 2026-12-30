"""Create the recommended 1,400-video subset from an existing fixed split.
Keeps category counts and train/validation membership; no videos are moved across splits.
"""
from pathlib import Path
import argparse, pandas as pd

COUNTS={
 'original':400,
 'DeepFakeDetection':200,
 'Deepfakes':200,
 'Face2Face':150,
 'FaceShifter':150,
 'FaceSwap':150,
 'NeuralTextures':150,
}
ap=argparse.ArgumentParser()
ap.add_argument('--input',default='data/FFPP_train_val_split.csv')
ap.add_argument('--output',default='data/FFPP_1400_train_val_split.csv')
ap.add_argument('--seed',type=int,default=42)
a=ap.parse_args()
df=pd.read_csv(a.input)
if 'Category' not in df:
    df['Category']=df['File Path'].astype(str).str.replace('\\\\','/',regex=False).str.split('/').str[0]
if 'Split' not in df: raise ValueError('Input split CSV must contain Split column.')
rng_seed=a.seed
parts=[]
for cat,n in COUNTS.items():
    c=df[df.Category.astype(str).str.lower()==cat.lower()]
    if len(c)<n: raise ValueError(f'{cat}: need {n} videos, found {len(c)}')
    # Preserve the existing train/val split ratio and sample within each split.
    n_train=round(n*0.8); n_val=n-n_train
    tr=c[c.Split.astype(str).str.lower().isin(['train'])]
    va=c[c.Split.astype(str).str.lower().isin(['val','validation'])]
    if len(tr)<n_train or len(va)<n_val:
        raise ValueError(f'{cat}: insufficient train/val rows: train={len(tr)}, val={len(va)}')
    parts.append(tr.sample(n=n_train,random_state=rng_seed))
    parts.append(va.sample(n=n_val,random_state=rng_seed))
small=pd.concat(parts).sample(frac=1,random_state=rng_seed).reset_index(drop=True)
Path(a.output).parent.mkdir(parents=True,exist_ok=True)
small.to_csv(a.output,index=False)
print('Saved:',a.output,'videos:',len(small))
print(pd.crosstab(small.Category,small.Split))
print('Labels:',small.Label.value_counts().to_dict())
