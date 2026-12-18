import csv,joblib,pandas as pd,numpy as np
from src.core import ROOT, DATA, LABELS, clean
from pathlib import Path
from src.inference import predict
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error,recall_score
import json,hashlib
from rebuild import URL,SHA256
from urllib.request import urlretrieve
from prepare_data import setup
setup()
Path("work").mkdir(exist_ok=True)
source=Path("work/all.parquet")
if not source.exists():
    urlretrieve(URL,source)
with source.open("rb") as f:
    if hashlib.file_digest(f,"sha256").hexdigest()!=SHA256:
        raise ValueError("BRAD checksum mismatch")
ids=set(pd.read_csv(ROOT/'data/raw/reviews.tsv',sep='\t',header=None,quoting=csv.QUOTE_NONE,usecols=[1])[1])
lab=pd.read_csv(DATA)
b=pd.read_parquet('work/all.parquet',columns=['review id','rating','review'])
b=b[~b['review id'].isin(ids)].drop_duplicates('review id').sample(frac=1,random_state=42)
seen=set(lab.normalized.str[:90])
for s in b.review.iloc[:300000]:
 seen.add(clean(s)[:90])
tail=b.iloc[300000:310000].copy()
tail['normalized']=tail.review.map(clean)
tail=tail[tail.normalized.str.len()>=5].drop_duplicates("normalized")
tail=tail[~tail.normalized.str[:90].isin(seen)].head(2000)
assert len(tail)==2000
tail[['review id']].to_csv('work/holdout.csv',index=False)
data={}
for name in ['reviews','neutral']:
 model=joblib.load(ROOT/f'models/{name}.joblib')
 for tag,df in [('external',tail),('original',lab[lab.split=='test'])]:
  out=predict(model,df.review.tolist(),df.rating.values)
  labels=np.select([df.rating<3,df.rating>3],['Negative','Positive'],'Neutral')
  good=out.Sentiment!='Unknown'
  y=out.Sentiment
  vals={'n':len(df),'unknown':int((~good).sum()),'accuracy':accuracy_score(labels,y),'macro':f1_score(labels,y,labels=LABELS,average='macro'),'neutral_n':int((labels=='Neutral').sum()),'neutral_hits':int(((labels=='Neutral')&(y=='Neutral')).sum()),'mae_rounded':mean_absolute_error(df.rating.values[good],out['Predicted stars'][good])}
  print(name,tag,vals,flush=True)
  data[name+tag]=vals
  Path('work/verification.json').write_text(json.dumps(data,indent=2))
