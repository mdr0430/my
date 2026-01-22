import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neural_network import MLPClassifier
from collections import Counter, defaultdict
from utils import sentiment_analysis, clf, vectorizer


# 1. 构建用户画像
def build_user_profile(user_id, data):
    user_data = data[data['user_id'] == user_id]
    if user_data.empty:
        return None
    liked_pids = user_data[user_data['rating'] >= 4]['product_id'].tolist()
    disliked_pids = user_data[user_data['rating'] < 4]['product_id'].tolist()
    rating_dist = user_data['rating'].value_counts().to_dict()

    all_preferences = []
    for _, row in user_data.iterrows():
        _, prefs = sentiment_analysis(row['review_text'], clf, vectorizer)
        all_preferences.extend(prefs)

    top_preferences = [p for p, _ in Counter(all_preferences).most_common(3)]
    profile = {
        'user_id': user_id,
        'liked_pids': liked_pids,
        'disliked_pids': disliked_pids,
        'rating_dist': rating_dist,
        'core_preferences': top_preferences
    }
    return profile


# 2. 协同过滤推荐
def collaborative_filtering_recommend(user_id, data, top_n=5):
    user_item_matrix = data.pivot_table(
        index='user_id',
        columns='product_id',
        values='rating',
        fill_value=0
    )

    if user_id not in user_item_matrix.index:
        return []

    user_similarity = cosine_similarity(user_item_matrix)
    target_user_idx = user_item_matrix.index.get_loc(user_id)
    similarity_scores = list(enumerate(user_similarity[target_user_idx]))
    similarity_scores = [(user_item_matrix.index[i], score) for i, score in similarity_scores if i != target_user_idx]
    similarity_scores = sorted([(uid, s) for uid, s in similarity_scores if s > 0], key=lambda x: x[1], reverse=True)

    user_rated_pids = user_item_matrix.loc[user_id][user_item_matrix.loc[user_id] > 0].index.tolist()
    all_pids = user_item_matrix.columns.tolist()
    candidate_pids = [pid for pid in all_pids if pid not in user_rated_pids]

    pid_pred_scores = {}
    for pid in candidate_pids:
        total_score = 0.0
        total_similarity = 0.0
        for sim_user_id, sim_score in similarity_scores[:10]:
            sim_user_rating = user_item_matrix.loc[sim_user_id, pid]
            if sim_user_rating > 0:
                total_score += sim_user_rating * sim_score
                total_similarity += sim_score
        if total_similarity > 0:
            pid_pred_scores[pid] = total_score / total_similarity
        else:
            pid_pred_scores[pid] = 0.0

    sorted_pids = sorted(pid_pred_scores.items(), key=lambda x: x[1], reverse=True)
    rec_pids = [pid for pid, _ in sorted_pids[:top_n]]
    return rec_pids


# 3. 内容过滤推荐
def content_based_recommend(user_profile, product_features, top_n=5):
    if not user_profile['core_preferences']:
        return []
    pid_scores = {}
    for pid, features in product_features.items():
        if pid in user_profile['disliked_pids']:
            continue
        match_score = 0
        for pref in user_profile['core_preferences']:
            attr = pref.split('_')[0]
            match_score += features['attr_scores'][attr]
        pid_scores[pid] = match_score
    sorted_pids = sorted(pid_scores.items(), key=lambda x: x[1], reverse=True)
    rec_pids = [pid for pid, _ in sorted_pids[:top_n]]
    return rec_pids


# 4. 深度学习推荐
def deep_learning_recommend(user_profile, product_features, top_n=5):
    if not user_profile['core_preferences']:
        return []
    pids = []
    features = []
    for pid, info in product_features.items():
        if pid not in user_profile['disliked_pids']:
            pids.append(pid)
            attr_vec = [info['attr_scores'][attr] for attr in
                        ['音质', '续航', '价格', '手感', '容量', '重量', '外观', '连接', '灯光', '充电', '静音']]
            feature_vec = attr_vec + [info['avg_rating'], info['review_count']]
            features.append(feature_vec)
    if not features:
        return []
    labels = [1 if pid in user_profile['liked_pids'] else 0 for pid in pids]
    mlp = MLPClassifier(hidden_layer_sizes=(32,), max_iter=100, random_state=42)
    mlp.fit(features, labels)
    probabilities = mlp.predict_proba(features)[:, 1]
    pid_probs = list(zip(pids, probabilities))
    pid_probs.sort(key=lambda x: x[1], reverse=True)
    rec_pids = [pid for pid, _ in pid_probs[:top_n]]
    return rec_pids


# 5. 混合推荐算法
def hybrid_recommend(user_id, data, product_features, top_n=5):
    user_profile = build_user_profile(user_id, data)
    if not user_profile:
        return cold_start_recommend(data, product_features, top_n)
    cf_recs = collaborative_filtering_recommend(user_id, data, top_n)
    cb_recs = content_based_recommend(user_profile, product_features, top_n)
    dl_recs = deep_learning_recommend(user_profile, product_features, top_n)

    pid_scores = {}
    for pid in cf_recs:
        pid_scores[pid] = pid_scores.get(pid, 0) + 0.4
    for pid in cb_recs:
        pid_scores[pid] = pid_scores.get(pid, 0) + 0.4
    for pid in dl_recs:
        pid_scores[pid] = pid_scores.get(pid, 0) + 0.2

    valid_pids = [(pid, score) for pid, score in pid_scores.items() if pid not in user_profile['disliked_pids']]
    valid_pids.sort(key=lambda x: x[1], reverse=True)
    final_recs = []
    for pid, _ in valid_pids[:top_n]:
        final_recs.append(product_features[pid]['product_name'])
    return final_recs


# 6. 冷启动处理
def cold_start_recommend(data, product_features, top_n=5, new_product_id=None):
    if new_product_id is None:
        product_stats = data.groupby('product_id').agg({
            'rating': 'mean',
            'user_id': 'count'
        }).reset_index()
        hot_products = product_stats[product_stats['rating'] >= 4].sort_values(
            by=['user_id', 'rating'], ascending=False
        )
        hot_pids = hot_products['product_id'].tolist()
        recs = [product_features[pid]['product_name'] for pid in hot_pids[:top_n]]
        return recs
    else:
        new_product = product_features[new_product_id]
        target_users = []
        for user_id in data['user_id'].unique():
            profile = build_user_profile(user_id, data)
            if profile and profile['core_preferences']:
                for pref in profile['core_preferences']:
                    attr = pref.split('_')[0]
                    if new_product['attr_scores'][attr] > 0:
                        target_users.append(user_id)
                        break
        return target_users[:top_n]


# 7. 推荐解释生成
def get_recommendation_explanation(user_id, data, product_features):
    user_profile = build_user_profile(user_id, data)
    if not user_profile:
        return ["为您推荐平台热门商品，基于多数用户好评"]
    explanations = []
    rec_names = hybrid_recommend(user_id, data, product_features, top_n=3)
    for name in rec_names:
        pid = [k for k, v in product_features.items() if v['product_name'] == name][0]
        product = product_features[pid]
        match_attrs = []
        for pref in user_profile['core_preferences']:
            attr = pref.split('_')[0]
            if product['attr_scores'][attr] > 0:
                match_attrs.append(attr)
        if match_attrs:
            explanations.append(
                f"您偏好{','.join(match_attrs)}，该商品在这些属性上评价良好（平均评分{product['avg_rating']:.1f}）")
        else:
            explanations.append(f"与您兴趣相似的用户普遍好评该商品（平均评分{product['avg_rating']:.1f}）")
    return explanations


# 8. A/B测试框架
def ab_test(data, product_features, test_size=0.2):
    all_users = data['user_id'].unique()
    test_users = all_users[:int(len(all_users) * test_size)]
    metrics = {
        'collaborative_filtering': {'accuracy': 0},
        'content_based': {'accuracy': 0},
        'hybrid': {'accuracy': 0}
    }
    for user_id in test_users:
        user_profile = build_user_profile(user_id, data)
        if not user_profile or not user_profile['liked_pids']:
            continue
        cf_recs = collaborative_filtering_recommend(user_id, data, top_n=5)
        cf_hit = len([pid for pid in cf_recs if pid in user_profile['liked_pids']])
        cf_acc = cf_hit / len(cf_recs) if cf_recs else 0

        cb_recs = content_based_recommend(user_profile, product_features, top_n=5)
        cb_hit = len([pid for pid in cb_recs if pid in user_profile['liked_pids']])
        cb_acc = cb_hit / len(cb_recs) if cb_recs else 0

        hybrid_rec_names = hybrid_recommend(user_id, data, product_features, top_n=5)
        hybrid_recs = [k for k, v in product_features.items() if v['product_name'] in hybrid_rec_names]
        hybrid_hit = len([pid for pid in hybrid_recs if pid in user_profile['liked_pids']])
        hybrid_acc = hybrid_hit / len(hybrid_recs) if hybrid_recs else 0

        metrics['collaborative_filtering']['accuracy'] += cf_acc
        metrics['content_based']['accuracy'] += cb_acc
        metrics['hybrid']['accuracy'] += hybrid_acc

    for algo in metrics:
        metrics[algo]['accuracy'] /= len(test_users)
    print("A/B测试结果（准确率）：")
    for algo, metric in metrics.items():
        print(f"{algo}: {metric['accuracy']:.2f}")
    return metrics