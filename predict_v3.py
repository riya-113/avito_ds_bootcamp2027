import pandas as pd 
import re
from catboost import CatBoostRanker
from features import add_relative_text_features
from features import add_trigram_features
def words(text):
    text=text.lower()
    text=text.replace('ё','е')
    tokens=re.findall(r'[а-яa-z]+|[0-9]+',text)
    return set(tokens)

model=CatBoostRanker()
model.load_model('avito_ranker_v3.cbm')
test=pd.read_csv('test.csv')
test['pctr_rank']=test.groupby('search_id')['pctr'].rank(
    method='min',ascending=False
)
max_pctr=test.groupby('search_id')['pctr'].transform('max')
test['pctr_gap']=max_pctr-test['pctr']
median_price=test.groupby('search_id')['price'].transform('median')
test['price_ratio']=test['price']/median_price.replace(0,float('nan'))
text_precision=[]
text_recall=[]
queries=test['query'].fillna('')
titles=test['title'].fillna('')
for query,title in zip(queries,titles):
    q=words(query)
    t=words(title)
    common=q&t
    precision=len(common)/max(len(t),1)
    recall=len(common)/max(len(q),1)
    text_precision.append(precision)
    text_recall.append(recall)
test['text_precision']=text_precision
test['text_recall']=text_recall
test=add_relative_text_features(test)
test=add_trigram_features(test)
features=model.feature_names_
print(features)
missing=set(features)-set(test.columns)
print('Недостающие признаки:',missing)
X_test=test[features]
predictions=test[['search_id','item_id']].copy()
predictions['score']=model.predict(X_test)
sample=pd.read_csv('sample_submission.csv')
keys=['search_id','item_id']
submission=sample[keys].merge(
    predictions,
    on=keys,
    how='left',
    sort=False,
    validate='one_to_one'
)
print(submission.head())
print(submission.shape)
print(submission.isna().sum())
if submission['score'].isna().any():
    raise ValueError('Есть пропущенные прогнозы')
submission.to_csv('submission_v3.csv', index=False)