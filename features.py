import re
from collections import Counter
from math import log
def add_relative_text_features(data):
    groups=data.groupby('search_id')
    data['precision_rank']=groups['text_precision'].rank(
        method='min',
        ascending=False
    )
    data['recall_rank']=groups['text_recall'].rank(
        method='min',
        ascending=False
    )
    max_precision=groups['text_precision'].transform('max')
    max_recall=groups['text_recall'].transform('max')
    data['precision_gap']=max_precision-data['text_precision']
    data['recall_gap']=max_recall-data['text_recall']
    return data
def trigrams(text):
    text=text.lower().replace('ё','е')
    text=''.join(c for c in text if c.isalnum())
    return{text[i:i+3] for i in range(len(text)-2)}

def add_trigram_features(data):
    tri_precision=[]
    tri_recall=[]
    queries=data['query'].fillna('')
    titles=data['title'].fillna('')
    for query,title in zip(queries,titles):
        q=trigrams(query)
        t=trigrams(title)
        common=q&t
        tri_precision.append(len(common)/max(len(t),1))
        tri_recall.append(len(common)/max(len(q),1))
    data['tri_precision']=tri_precision
    data['tri_recall']=tri_recall
    groups=data.groupby('search_id')
    data['tri_precision_rank']=groups['tri_precision'].rank(
        method='min',ascending=False
    )
    data['tri_recall_rank']=groups['tri_recall'].rank(
        method='min',ascending=False
    )
    return data
def add_title_start(data):
    result=[]
    queries=data['query'].fillna('')
    titles=data['title'].fillna('')
    for query,title in zip(queries,titles):
        q = re.findall(r'[а-яa-z]+|[0-9]+', query.lower().replace('ё','е'))
        t = re.findall(r'[а-яa-z]+|[0-9]+', title.lower().replace('ё','е'))
        match=int(len(q)>0 and t[:len(q)]==q)
        result.append(match)
    data['title_start']=result
    return data
def add_personal_ranks(data):
    search_ids=data['search_id']
    rules=[
        ('item_views', data['user_item_views_7d'],False),
        ('logcat_share',data['user_logcat_view_share_7d'],False),
        ('view_recency',data['user_item_hours_since_view'],True),
        ('usual_price', data['price_vs_user_logcat_median_7d'].abs(),True),
    ]
    for name,values, ascending in rules:
        group=values.groupby(search_ids,sort=False)
        data[f'{name}_rank']=group.rank(method='min',ascending=ascending)
        if ascending:
            data[f'{name}_gap']=values-group.transform('min')
        else:
            data[f'{name}_gap']=-values+group.transform('max')
    groups=data.groupby('search_id',sort=False)
    data['price_rank']=groups['price'].rank(method='min',ascending=True)
    data['age_rank']=groups['item_age_days'].rank(method='min',ascending=True)
    return data

def fit_title_idf(data, tokenize):
    titles = data['title'].dropna().unique()
    counts = Counter()
    for title in titles:
        counts.update(tokenize(title))
    total = len(titles)
    idf = {
        word:1+log((total+1)/(count + 1))
        for word, count in counts.items()
    }
    return idf,1+log(total+1)
def add_idf_recall(data, idf, unknown_weight, tokenize):
    scores = []
    for query, title in zip(data['query'].fillna(''), data['title'].fillna('')):
        query_words = tokenize(query)
        title_words = tokenize(title)
        total = sum(idf.get(word,unknown_weight) for word in query_words)
        matched = sum(
            idf.get(word,unknown_weight)for word in query_words & title_words
        )
        scores.append(matched/total if total else 0.0)
    data['idf_recall']=scores
    return data