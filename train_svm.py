import pandas as pd
import jieba
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score


# 1. 数据加载与预处理
def load_and_process_data(filepath):
    df = pd.read_csv(filepath)

    # 中文分词
    def cut_words(text):
        return " ".join(jieba.cut(str(text)))

    df['cut_comment'] = df['comment'].apply(cut_words)
    return df


# 2. 训练模型
def train_svm_model():
    print("正在加载数据...")
    df = load_and_process_data('ecommerce_comments.csv')

    X = df['cut_comment']
    y = df['sentiment']

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("正在提取 TF-IDF 特征...")
    vectorizer = TfidfVectorizer(max_features=2000)  # 限制特征维度
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("正在训练 SVM 模型...")
    svc = SVC(kernel='linear', probability=True)  # 使用线性核
    svc.fit(X_train_vec, y_train)

    # 预测与评估
    y_pred = svc.predict(X_test_vec)
    print("--- SVM 模型评估报告 ---")
    print(classification_report(y_test, y_pred))
    print(f"准确率: {accuracy_score(y_test, y_pred):.4f}")

    # 保存模型用于系统展示
    joblib.dump(svc, 'svm_model.pkl')
    joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
    print("模型已保存为 svm_model.pkl")


if __name__ == "__main__":
    train_svm_model()