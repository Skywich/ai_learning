import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import sklearn as sl
import matplotlib.pyplot as plt



def house_data(samples = 2000):
    area = np.random.uniform(25,300,samples)
    bedrooms = np.random.randint(1,4,samples)

    noise = np.random.normal(0,20,samples)
    #万元
    price = -50 + 0.5*area + 20*bedrooms + noise

    return pd.DataFrame({
        "area":area,
        "bedrooms":bedrooms,
        "price":price
    })

house_data = house_data()

X = house_data[["area","bedrooms"]]
y = house_data["price"]
X_train,X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model2 = LinearRegression()
model2.fit(X_train,y_train)


plt.figure(figsize=(10,6))

plt.scatter(X_train["area"],y_train, color="steelblue", alpha=0.3, label="真实数据",s=5)
x_line = np.linspace(house_data["area"].min(), house_data["area"].max(), 1600).reshape(-1, 1)
X_pred = pd.DataFrame({
    "area": x_line.flatten(),  # 展开成一维
    "bedrooms": np.full_like(x_line.flatten(), X_train["bedrooms"].mean()) # 卧室数用平均值
})
y_line = model2.predict(X_pred)

plt.plot(x_line, y_line, color="red", linewidth=2, label="拟合直线")

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

plt.xlabel("面积 (㎡)")
plt.ylabel("价格 (万元)")
plt.title("双特征线性回归：面积 + 卧室数 → 价格")
plt.legend()
plt.grid(alpha=0.3)
plt.show()