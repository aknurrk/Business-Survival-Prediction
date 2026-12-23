"""Pass the path to Yelp's business JSON Lines file. Never redistribute the input."""
import json, sys
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
import numpy as np

def restaurants(path):
    with open(path,encoding='utf8') as f:
        for line in f:
            r=json.loads(line)
            if 'Restaurants' in (r.get('categories') or '').split(', '):
                yield r

data=list(restaurants(sys.argv[1]))
x=np.array([[r['stars'], np.log1p(r['review_count'])] for r in data])
y=np.array([1-r['is_open'] for r in data])
city=np.array([(r['state']+' '+r['city']).casefold().strip() for r in data])
train,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=7).split(x,y,city))
assert not set(city[train]) & set(city[test])
model=LogisticRegression().fit(x[train],y[train])
print('Held-out restaurants',len(test),'Snapshot AUC',roc_auc_score(y[test],model.predict_proba(x[test])[:,1]))
