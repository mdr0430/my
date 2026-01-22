import pandas as pd
import numpy as np
from collections import Counter, defaultdict
import jieba
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ===================== 1. 情感词典 =====================
POSITIVE_WORDS = {'好', '棒', '清晰', '给力', '舒服', '稳定', '快', '高', '实惠', '推荐',
                  '流畅', '耐用', '轻便', '美观', '灵敏', '持久', '便宜', '划算', '满意', '优秀'}
NEGATIVE_WORDS = {'差', '卡', '断', '慢', '重', '贵', '吵', '不灵敏', '虚标', '不推荐',
                  '卡顿', '耗电', '笨重', '难看', '失灵', '短暂', '昂贵', '坑', '失望', '糟糕'}
ATTRIBUTES = ['音质', '续航', '价格', '手感', '容量', '重量', '外观', '连接', '灯光', '充电', '静音']


# ===================== 2. 朴素贝叶斯情感分类 =====================
def train_naive_bayes(data):
    def preprocess(text):
        stopwords = {'的', '了', '是', '我', '你', '他', '它', '都', '也', '就', '还', '很', '太', '有点', '比较'}
        return ' '.join([w for w in jieba.lcut(text) if w not in stopwords and w.strip()])

    texts = [preprocess(text) for text in data['review_text']]
    labels = [1 if score >= 4 else 0 for score in data['rating']]

    vectorizer = CountVectorizer(vocabulary=list(POSITIVE_WORDS | NEGATIVE_WORDS))
    X = vectorizer.fit_transform(texts)

    clf = MultinomialNB()
    clf.fit(X, labels)

    return clf, vectorizer


# ===================== 3. 情感分析+属性提取 =====================
def sentiment_analysis(text, clf, vectorizer):
    def preprocess(text):
        stopwords = {'的', '了', '是', '我', '你', '他', '它', '都', '也', '就', '还', '很', '太', '有点', '比较'}
        return ' '.join([w for w in jieba.lcut(text) if w not in stopwords and w.strip()])

    if not text or text.strip() == '':
        sentiment = 0
    else:
        processed_text = preprocess(text)
        X = vectorizer.transform([processed_text])
        sentiment = clf.predict(X)[0]

    preferences = []
    for attr in ATTRIBUTES:
        if attr in text:
            pref_type = "正面" if sentiment == 1 else "负面"
            preferences.append(f"{attr}_{pref_type}")

    return sentiment, preferences


# ===================== 4. 数据加载+模型初始化 =====================
def load_data(file_path):
    try:
        data = pd.read_csv(file_path)
    except:
        data = pd.DataFrame({
            'user_id': [1, 2, 3],
            'product_id': [101, 102, 103],
            'product_name': ['无线耳机', '充电宝', '机械键盘'],
            'product_desc': ['高音质无线耳机', '20000mAh长续航充电宝', '人体工学手感键盘'],
            'review_text': ['音质很好，连接稳定', '续航太差，充电慢', '手感不错，价格划算'],
            'rating': [5, 1, 4],
            'purchase_time': ['2026-01-01', '2026-01-02', '2026-01-03']
        })
        data.to_csv(file_path, index=False)
    data = data.fillna('').dropna().reset_index(drop=True)
    return data


# 全局初始化
DATA_PATH = 'data/reviews.csv'
import os

if not os.path.exists('data'):
    os.makedirs('data')
data = load_data(DATA_PATH)
clf, vectorizer = train_naive_bayes(data)


# ===================== 5. 商品特征提取 =====================
def extract_product_features(data):
    product_features = {}
    product_groups = data.groupby('product_id')
    for pid, group in product_groups:
        product_info = {
            'product_name': group['product_name'].iloc[0] if len(group) > 0 else '未知商品',
            'product_desc': group['product_desc'].iloc[0] if len(group) > 0 else '无描述',
            'avg_rating': group['rating'].mean() if len(group) > 0 else 3.0,
            'review_count': len(group)
        }

        attr_scores = defaultdict(int)
        all_preferences = []
        for _, row in group.iterrows():
            _, prefs = sentiment_analysis(row['review_text'], clf, vectorizer)
            all_preferences.extend(prefs)

        attr_counter = Counter(all_preferences)
        for attr in ATTRIBUTES:
            positive_count = attr_counter.get(f"{attr}_正面", 0)
            negative_count = attr_counter.get(f"{attr}_负面", 0)
            attr_scores[attr] = positive_count - negative_count

        product_info['attr_scores'] = dict(attr_scores)
        product_features[pid] = product_info
    return product_features