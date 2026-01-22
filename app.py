from flask import Flask, request, jsonify
import pandas as pd
import sqlite3
from utils import load_data, extract_product_features, clf, vectorizer, sentiment_analysis
from recommender import hybrid_recommend, get_recommendation_explanation, ab_test, build_user_profile

app = Flask(__name__)
DATA_PATH = 'data/reviews.csv'
DB_PATH = 'recommendation.db'


# 初始化数据库
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS user_profiles
                 (user_id INTEGER PRIMARY KEY, profile TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS product_features
                 (product_id INTEGER PRIMARY KEY, features TEXT)''')
    conn.commit()
    conn.close()


# 加载数据
data = load_data(DATA_PATH)
product_features = extract_product_features(data)
init_db()


# 首页：纯Python生成HTML
@app.route('/', methods=['GET', 'POST'])
def index():
    recommendations = []
    explanations = []
    if request.method == 'POST':
        user_id = int(request.form.get('user_id', 1))
        recommendations = hybrid_recommend(user_id, data, product_features, top_n=3)
        explanations = get_recommendation_explanation(user_id, data, product_features)

    # 生成推荐结果HTML
    rec_html = ""
    if recommendations:
        for i in range(len(recommendations)):
            rec_html += f'''
            <div class="item">
                <h4>{i + 1}. {recommendations[i]}</h4>
                <p class="explanation">推荐理由：{explanations[i]}</p>
            </div>
            '''
    else:
        rec_html = "<p>请输入用户ID获取个性化推荐</p>"

    # 完整HTML
    html = f'''
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="UTF-8">
        <title>基于评论的个性化推荐系统</title>
        <style>
            body {{ font-family: Arial, sans-serif; max-width: 1000px; margin: 0 auto; padding: 20px; }}
            .container {{ text-align: center; margin-top: 50px; }}
            .input-group {{ margin: 20px 0; }}
            input {{ padding: 10px; width: 200px; margin: 0 10px; }}
            button {{ padding: 10px 25px; background: #007bff; color: white; border: none; border-radius: 5px; cursor: pointer; }}
            .recommendation-box {{ margin-top: 30px; padding: 20px; border: 1px solid #eee; border-radius: 10px; }}
            .item {{ margin: 15px 0; padding: 10px; background: #f8f9fa; border-radius: 5px; }}
            .explanation {{ color: #666; font-size: 0.9em; margin-top: 5px; }}
            .submit-review {{ margin-top: 50px; padding-top: 30px; border-top: 1px dashed #eee; }}
            .submit-review input {{ width: 150px; margin: 5px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>基于评论的个性化推荐系统</h1>
            <div class="input-group">
                <form method="POST">
                    <label for="user_id">输入用户ID（1-10）：</label>
                    <input type="number" id="user_id" name="user_id" min="1" max="10" value="1" required>
                    <button type="submit">获取推荐</button>
                </form>
            </div>
            <div class="recommendation-box">
                <h3>推荐商品：</h3>
                {rec_html}
            </div>
            <div class="submit-review">
                <h3>提交新评论（实时更新推荐）</h3>
                <form id="reviewForm">
                    <input type="number" name="user_id" placeholder="用户ID" required>
                    <input type="number" name="product_id" placeholder="商品ID" required>
                    <input type="text" name="product_name" placeholder="商品名称" required>
                    <input type="text" name="product_desc" placeholder="商品描述" required>
                    <input type="text" name="review_text" placeholder="评论内容" required>
                    <input type="number" name="rating" placeholder="评分（1-5）" min="1" max="5" required>
                    <input type="date" name="purchase_time" required>
                    <button type="button" onclick="submitReview()">提交评论</button>
                </form>
                <p id="submitResult" style="margin-top: 10px; color: green;"></p>
            </div>
        </div>
        <script>
            function submitReview() {{
                const formData = new FormData(document.getElementById('reviewForm'));
                fetch('/submit_review', {{
                    method: 'POST',
                    body: formData
                }})
                .then(response => response.json())
                .then(data => {{
                    document.getElementById('submitResult').textContent = data.message;
                    document.getElementById('reviewForm').reset();
                }});
            }}
        </script>
    </body>
    </html>
    '''
    return html


# 提交评论接口
@app.route('/submit_review', methods=['POST'])
def submit_review():
    global data, product_features
    user_id = int(request.form.get('user_id'))
    product_id = int(request.form.get('product_id'))
    product_name = request.form.get('product_name')
    product_desc = request.form.get('product_desc')
    review_text = request.form.get('review_text')
    rating = int(request.form.get('rating'))
    purchase_time = request.form.get('purchase_time')

    new_row = pd.DataFrame([{
        'user_id': user_id,
        'product_id': product_id,
        'product_name': product_name,
        'product_desc': product_desc,
        'review_text': review_text,
        'rating': rating,
        'purchase_time': purchase_time
    }])
    data = pd.concat([data, new_row], ignore_index=True)
    data.to_csv(DATA_PATH, index=False)

    product_features = extract_product_features(data)
    user_profile = build_user_profile(user_id, data)

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('REPLACE INTO user_profiles (user_id, profile) VALUES (?, ?)',
              (user_id, str(user_profile)))
    c.execute('REPLACE INTO product_features (product_id, features) VALUES (?, ?)',
              (product_id, str(product_features[product_id])))
    conn.commit()
    conn.close()

    return jsonify({"status": "success", "message": "评论提交成功，推荐已更新！"})


# A/B测试接口
@app.route('/run_ab_test', methods=['GET'])
def run_ab_test():
    metrics = ab_test(data, product_features)
    return jsonify(metrics)


if __name__ == '__main__':
    app.run(debug=True)