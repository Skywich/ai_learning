# 1. 导入需要的全部库
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np

# ====================== 解决 matplotlib 中文乱码（关键代码）======================
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号
# ==============================================================================

# --------------------------
# 2. 加载鸢尾花数据集
# --------------------------
iris = datasets.load_iris()  # 加载sklearn内置鸢尾花数据集
X = iris.data                # X：4个特征（萼片长、萼片宽、花瓣长、花瓣宽）
y = iris.target              # y：真实的3类花的标签（0/1/2）

# --------------------------
# 3. 数据标准化
# --------------------------
# K-Means基于距离计算，必须先标准化，避免量纲影响
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # fit：学习均值方差 + transform：标准化数据

# --------------------------
# 4. 创建并训练K-Means模型
# --------------------------
# n_clusters=3：指定聚为3类（对应鸢尾花3个真实品种）
# random_state=42：固定随机种子，保证每次运行结果完全一致
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X_scaled)  # 执行聚类：迭代更新簇中心点、分配样本

# --------------------------
# 5. 获取聚类预测结果
# --------------------------
y_kmeans = kmeans.predict(X_scaled)  # 给所有样本分配聚类簇标签

# --------------------------
# 6. 可视化对比：真实标签 vs K-Means聚类结果
# --------------------------
plt.figure(figsize=(12, 5))  # 设置整张画布大小

# 左子图：原始数据真实分类（只用前2个特征做2D展示）
plt.subplot(121)
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis')
plt.title("鸢尾花 真实类别分布")
plt.xlabel("萼片长度")
plt.ylabel("萼片宽度")

# 右子图：K-Means聚类结果 + 标出聚类中心点
plt.subplot(122)
plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, cmap='viridis')
# 绘制聚类中心（红色星号，醒目突出）
plt.scatter(kmeans.cluster_centers_[:, 0], 
            kmeans.cluster_centers_[:, 1], 
            s=300, c='red', marker='*', label='聚类中心')
plt.title("K-Means 聚类结果")
plt.xlabel("萼片长度")
plt.ylabel("萼片宽度")
plt.legend()

plt.tight_layout()  # 自动调整子图间距
plt.show()

# --------------------------
# 7. 计算聚类准确率
# --------------------------
# 注意：K-Means是无监督算法，本身没有标签；这里用真实标签仅做效果验证
accuracy = accuracy_score(y, y_kmeans)
print(f"聚类准确率：{accuracy:.2f}")

# --------------------------
# 8. 分析每个簇的真实花品种组成
# --------------------------
print("\n===== 每个簇的真实类别构成 =====")
for i in range(3):
    # 找到当前簇i的所有样本索引
    cluster = np.where(y_kmeans == i)[0]
    print(f"\n簇 {i} 的组成:")
    # 统计该簇内，每一种真实鸢尾花的数量
    for iris_type in range(3):
        count = np.sum(y[cluster] == iris_type)
        print(f"  {iris.target_names[iris_type]}：{count}")
        