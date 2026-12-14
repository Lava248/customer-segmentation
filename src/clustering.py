import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

df=pd.read_csv(r"C:\CustomerSegmentation\data\customer_segmentation_dataset.csv",sep=",")
print("head:")
print(df.head(5))
print("info:")
print(df.info())
print("describe:")
print(df.describe())
print("null values:")
print(df.isnull().sum())
X=df[["AnnualIncome_k","SpendingScore"]]

# Feature scaling
scale=StandardScaler()
X_scaled=scale.fit_transform(X)
print("scaling data")
print(X_scaled)
# kMeans execution
model=KMeans(n_clusters=5,random_state=42,n_init=10)
model.fit(X_scaled)

# Save trained model and scaler
# Save trained model and scaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(model, os.path.join(MODEL_DIR, "kmeans_model.pkl"))
joblib.dump(scale, os.path.join(MODEL_DIR, "scaler.pkl"))

print("Model and scaler saved successfully!")
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/kmeans_model.pkl")
joblib.dump(scale, "models/scaler.pkl")

print("Model and scaler saved successfully!")
df["Cluster"]=model.labels_
print("counting the values:")
print(df["Cluster"].value_counts())
print(df.groupby("Cluster").mean(numeric_only=True))

print("labels:")
print(model.labels_)
# centroids
print("centroids:")
print(model.cluster_centers_)

#new customer testing 

new_inc=float(input("enetr your annual inccome :"))
new_spe=float(input("enetr your spending score :"))
new_cus = pd.DataFrame(
    [[new_inc, new_spe]],
    columns=["AnnualIncome_k", "SpendingScore"]
)

new_scaled = scale.transform(new_cus)
pred = model.predict(new_scaled)

print(f"Prediction: {pred[0]}")

# Graph visualization
plt.figure(figsize=(8, 6))
plt.scatter(X_scaled[:,0],X_scaled[:,1],c=model.labels_,s=50)


# for new customer
plt.scatter(new_scaled[:,0],new_scaled[:,1],color="black",marker="*",s=350,label=f"new customer prediction:{pred[0]}")

plt.scatter(model.cluster_centers_[:,0],model.cluster_centers_[:,1],c='red',s=200,marker='X',label='Centroids')
plt.xlabel("Annual Income (k)")
plt.ylabel("Spending Score")
plt.title("Customer Segments")
plt.legend()
plt.show()