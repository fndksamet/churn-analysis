from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# =========================
# 1. Data Loading
# =========================
df = pd.read_csv("churn.csv")


# =========================
# 2. Initial Data Inspection
# =========================
print(df.head())
print(df.shape)   # Veri boyutu
print(df.info())  # Kolon tipleri ve null kontrolü


# =========================
# 3. Data Cleaning
# =========================
# TotalCharges sayısal olması gerekirken object geldiği için düzeltiyoruz
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

print(df.isnull().sum())  # Eksik veri kontrolü


# =========================
# 4. Target Analysis
# =========================
print(df["Churn"].value_counts(normalize=True))
# %26 churn oranı var. Bu yüksek bir oran; yaklaşık her 4 müşteriden 1’i ayrılıyor.


# =========================
# 5. Contract vs Churn
# =========================
print(df.groupby("Contract")["Churn"].value_counts(normalize=True))
# En yüksek churn month-to-month müşterilerde (~%42).
# Bu, sözleşme tipinin churn üzerinde güçlü bir etkisi olduğunu gösteriyor.

contract_churn = df.groupby("Contract")["Churn"].value_counts(normalize=True).unstack()

contract_churn.plot(kind="bar")

plt.title("Churn Rate by Contract Type")
plt.ylabel("Churn Rate")
plt.xlabel("Contract Type")
plt.xticks(rotation=0)
plt.legend(title="Churn")

plt.show()
#Month-to-month sözleşmeye sahip müşterilerde churn oranı diğer sözleşme tiplerine göre belirgin şekilde daha yüksektir.


# =========================
# 6. General Tenure Analysis
# =========================
print(df.groupby("Churn")["tenure"].mean())
# Churn eden müşteriler, churn etmeyenlere kıyasla daha kısa süreli müşterilerdir.


# =========================
# 7. Contract + Tenure Analysis
# =========================
print(df.groupby(["Churn", "Contract"])["tenure"].mean())
# Month-to-month müşterilerde churn edenlerin ortalama tenure değeri daha düşüktür (14 ay vs 21 ay).
# Bu, churn'ün özellikle erken dönemlerde yoğunlaştığını düşündürüyor.


# =========================
# 8. Contract + MonthlyCharges Analysis
# =========================
print(df.groupby(["Churn", "Contract"])["MonthlyCharges"].mean())
# Aylık ücret ile churn arasında pozitif ilişki gözlemleniyor.
# Bu etki özellikle month-to-month segmentinde daha anlamlı görünüyor.

# Özet insight:
# Esnek sözleşmeli (month-to-month), kısa süreli ve görece daha yüksek ücret ödeyen müşteriler
# churn etme eğilimindedir.


# =========================
# 9. Price Segmentation(Fauture eng)
# =========================
df["charge_group"] = pd.cut(
    df["MonthlyCharges"],
    bins=[0, 30, 70, 120],
    labels=["low", "medium", "high"]
)

print(df["charge_group"].value_counts())

# =========================
# 10. Tenure Segmentation (Feature Engineering)
# =========================
df["tenure_group"] = pd.cut(
    df["tenure"],
    bins=[0, 12, 24, 72],
    labels=["0-12", "12-24", "24+"]
)

print(df["tenure_group"].value_counts())
print(df.groupby("tenure_group")["Churn"].value_counts(normalize=True))

# Tenure segmenti oluşturuldu.
# Müşterileri kalış sürelerine göre gruplamak için kullanıldı. (0-12, 12-24, 24+ ay).
#Amaç: churn davranışının erken mi yoksa geç dönemde mi yoğunlaştığını analiz etmek.


# =========================
# 11. Month-to-month + Price Segment vs Churn
# =========================
print(
    df[df["Contract"] == "Month-to-month"]
    .groupby("charge_group")["Churn"]
    .value_counts(normalize=True)
)


# Month-to-month müşterilerde fiyat segmenti yükseldikçe churn oranı da artmaktadır.
# Bu durum, fiyat hassasiyetinin bu segmentte önemli bir churn driver’ı olduğunu gösterir.

charge_churn = df[df["Contract"] == "Month-to-month"] \
    .groupby("charge_group")["Churn"] \
    .value_counts(normalize=True) \
    .unstack()

charge_churn.plot(kind="bar")

plt.title("Churn Rate by Price Segment (Month-to-Month)")
plt.ylabel("Churn Rate")
plt.xlabel("Price Segment")
plt.xticks(rotation=0)
plt.legend(title="Churn")

plt.show()

#Month-to-month müşterilerde fiyat segmenti arttıkça churn oranı da artmaktadır.


# =========================
# 12. Month-to-month + TechSupport vs Churn
# =========================
print(
    df[df["Contract"] == "Month-to-month"]
    .groupby("TechSupport")["Churn"]
    .value_counts(normalize=True)
    .unstack()
)
# Month-to-month müşterilerde teknik destek almayanların churn oranı (~%50),
# teknik destek alanlara (~%30) göre belirgin şekilde daha yüksektir.

tech_churn = df[df["Contract"] == "Month-to-month"] \
    .groupby("TechSupport")["Churn"] \
    .value_counts(normalize=True) \
    .unstack()

tech_churn.plot(kind="bar")

plt.title("Churn Rate by Tech Support (Month-to-Month)")
plt.ylabel("Churn Rate")
plt.xlabel("Tech Support")
plt.xticks(rotation=0)
plt.legend(title="Churn")

plt.show()


# =========================
# 13. High-Risk Customer Segment
# =========================
print(
    df[
        (df["Contract"] == "Month-to-month") &
        (df["charge_group"] == "high") &
        (df["TechSupport"] == "No") &
        (df["InternetService"] == "Fiber optic")
    ]["Churn"].value_counts(normalize=True)
)
# Yüksek fiyatlı fiber hizmet kullanan, teknik destek almayan ve aylık sözleşmeye sahip müşteriler,
# en yüksek churn riskine sahiptir (~%57).

# =========================
# 14. Correlation Heatmap
# =========================

df_encoded = df.copy()

df_encoded["Churn"] = df_encoded["Churn"].map({"Yes": 1, "No": 0})
df_encoded["TechSupport"] = df_encoded["TechSupport"].map({
    "Yes": 1,
    "No": 0,
    "No internet service": 0
})

plt.figure(figsize=(8,6))

sns.heatmap(
    df_encoded[["tenure", "MonthlyCharges", "TotalCharges", "Churn", "TechSupport"]].corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.show()

# tenure ile churn arasında negatif ilişki vardır (müşteri ne kadar uzun kalırsa churn ihtimali düşer)
# MonthlyCharges ile churn arasında pozitif ilişki vardır
# TechSupport ile churn arasında negatif ilişki vardır
# Bu bulgular, yukarıda yapılan EDA analizlerini desteklemektedir.
# =========================
# 15. Modeling
# =========================

df_ml = df.copy()


df_ml.dropna(inplace=True)


df_ml["Churn"] = df_ml["Churn"].map({"Yes": 1, "No": 0})


df_ml = df_ml.drop(["customerID", "charge_group", "tenure_group"], axis=1)
# charge_group ve tenure_group EDA amaçlı oluşturulmuş segment kolonlarıdır.
# Modelde zaten MonthlyCharges ve tenure bulunduğu için tekrar oluşturmamaları adına çıkarılmıştır.

df_ml = pd.get_dummies(df_ml, drop_first=True)

# Feature / Target ayrımı
X = df_ml.drop("Churn", axis=1)
y = df_ml["Churn"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model eğitimi
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("\n--- Model Performans Raporu ---")
print(classification_report(y_test, y_pred))

# Feature importance
importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=importance.values, y=importance.index)
plt.title("Modelin Karar Verirken Önem Verdiği Özellikler")
plt.xlabel("Önem Skoru")
plt.ylabel("Özellikler")
plt.show()


# =========================
# 16. Final EDA Insights
# =========================
# 1) Month-to-month müşteriler en yüksek churn oranına sahiptir.
# 2) Bu segmentte churn eden müşteriler daha kısa süreli müşterilerdir.
# 3) Fiyat arttıkça churn artmaktadır.
# 4) Teknik destek almayan müşterilerde churn belirgin şekilde yüksektir.
# 5) En riskli profil:
#    Month-to-month + high price + No TechSupport + Fiber optic
#“EDA’da bulduğum şeyleri model de doğruladı.”