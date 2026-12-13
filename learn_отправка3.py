import pandas as pd 
import math
from catboost import CatBoostRanker,Pool
import re
from features import add_relative_text_features
from features import add_trigram_features

def words(text):
    text=text.lower()
    text=text.replace('ё','е')
    tokens=re.findall(r'[а-яa-z]+|[0-9]+',text)
    return set(tokens)
def dcg(targets):
    s = 0
    for i in range(min(10, len(targets))):
        s += targets[i] / math.log2(i + 2)
    return s

def  idcg(targets):
    s=0
    targets2=sorted(targets,reverse=True)
    for i in range(min(10, len(targets2))):
        s += targets2[i] / math.log2(i + 2)
    return s
def ndcg(targets):
    ideal=idcg(targets)
    if ideal==0:
        return None
    k=dcg(targets)/idcg(targets)
    return(k)


def evaluate(data, score_column):
    data=data.sort_values(
    ['search_id',score_column,'item_id'],
    ascending=[True,False,True]
    )
    scores=[]
    for search_id, group in data.groupby('search_id'):
        targets=group['target'].tolist()
        score=ndcg(targets)
        if score is not None:
            scores.append(score)
    if not scores:
        return None
    mean_ndcg=sum(scores)/len(scores)
    return(mean_ndcg)

train=pd.read_csv('train.csv')
train['search_size']=train.groupby('search_id')['item_id'].transform('size')
train['pctr_rank']=train.groupby('search_id')['pctr'].rank(method='min',ascending=False)
median_price=train.groupby('search_id')['price'].transform('median')
train['price_ratio']=train['price']/median_price.replace(0,float('nan'))
max_pctr=train.groupby('search_id')['pctr'].transform('max')
train['pctr_gap']=max_pctr-train['pctr']
text_precision=[]
text_recall=[]
missing_numbers=[]
queries=train['query'].fillna('')
titles=train['title'].fillna('')
for query, title in zip(queries,titles):
    q=words(query)
    t=words(title)
    common=q&t
    precision=len(common)/max(len(t),1)
    recall=len(common)/max(len(q),1)
    text_precision.append(precision)
    text_recall.append(recall)
train['text_precision']=text_precision
train['text_recall']=text_recall
train=add_relative_text_features(train)
train=add_trigram_features(train)
features=[
    'pctr', 
    'pctr_rank',
    'pctr_gap',
    'price',
    'price_ratio',
    'item_age_days',
    'user_known',
    'user_history_present',
    'user_views_7d',
    'user_item_views_7d',
    'user_logcat_views_7d',
    'user_item_hours_since_view',
    'user_logcat_view_share_7d',
    'user_logcat_hours_since_view',
    'user_logcat_median_view_price_7d',
    'price_vs_user_logcat_median_7d',
    'text_precision',
    'text_recall',
    'precision_rank',
    'recall_rank',
    'precision_gap',
    'recall_gap',
    'tri_precision',
    'tri_recall',
    'tri_precision_rank',
    'tri_recall_rank'
    ]
train=train.sort_values('search_id')
print('Количество признаков:',len(features))
print('Количество строк:',len(train))
full_pool=Pool(
    data=train[features],
    label=train['target'],
    group_id=train['search_id']
)
model=CatBoostRanker(
    iterations=152,
    depth=6,
    learning_rate=0.05,
    loss_function='YetiRank',
    random_seed=42,
    verbose=50
)
model.fit(full_pool)
model.save_model('avito_ranker_v3.cbm')
print('все 3')