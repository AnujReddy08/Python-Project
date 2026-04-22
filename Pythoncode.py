import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


#EDA Analysis:

df = pd.read_csv("master.csv")

sns.set_style("whitegrid")
sns.set_context("talk")

print("First 5 rows:")
print(df.head())
print("\nDataset Info:")
print(df.info())
print("\nStatistical Summary:")
print(df.describe())
print("\nColumn Names")
print(df.columns)
print("Shape ")
print(df.shape)

# Correlation Heatmap
plt.figure()
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Matrix")
plt.show()

# Histogram
df.hist(figsize=(10, 8))
plt.show()

# Null values
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())



# OBJECTIVE 2 :
# Visualization of the data



# GRAPH 1: Total Suicides by Year (Line Plot)
plt.figure(figsize=(10,6))
yearly = df.groupby("year")["suicides_no"].sum()

sns.lineplot(x=yearly.index, y=yearly.values, marker='o')

plt.title("Total Suicides Over Years", fontsize=16, fontweight='bold')
plt.xlabel("Year")
plt.ylabel("Number of Suicides")
plt.grid(True)
plt.show()


# GRAPH 2: Suicides by Gender (Bar Chart)

plt.figure(figsize=(8,6))
gender = df.groupby('sex')['suicides/100k pop'].mean()

sns.barplot(x=gender.index, y=gender.values, )

plt.title("Total Suicides by Gender", fontsize=16, fontweight='bold')
plt.xlabel("Gender")
plt.ylabel("Number of Suicides")
plt.show()


# GRAPH 3: Age Group Distribution (Pie Chart)

plt.figure(figsize=(8,8))
age_data = df.groupby("age")["suicides_no"].sum()

plt.pie(age_data, labels=age_data.index, autopct='%1.1f%%',
        colors=sns.color_palette("pastel"))

plt.title("Suicides Distribution by Age Group", fontsize=16, fontweight='bold')
plt.show()



# GRAPH 4: Top 10 Countries (Horizontal Bar)

plt.figure(figsize=(10,6))
top_countries = df.groupby("country")["suicides_no"].sum().nlargest(10)

sns.barplot(x=top_countries.values, y=top_countries.index, )

plt.title("Top 10 Countries by Suicides", fontsize=16, fontweight='bold')
plt.xlabel("Number of Suicides")
plt.ylabel("Country")
plt.show()


# OBJECTIVE 3:
# To detect and remove outliers using statistical methods (IQR).

numeric_df = df.select_dtypes(include=['int64', 'float64'])

plt.figure(figsize=(12,6))
sns.boxplot(data=numeric_df, )
plt.title("Before Outlier Removal", fontsize=16, fontweight='bold')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# APPLY IQR METHOD
Q1 = numeric_df.quantile(0.25)
Q3 = numeric_df.quantile(0.75)
IQR = Q3 - Q1

df_clean = numeric_df[~((numeric_df < (Q1 - 1.5 * IQR)) | 
                        (numeric_df > (Q3 + 1.5 * IQR))).any(axis=1)]

print("Shape before:", numeric_df.shape)
print("Shape after:", df_clean.shape)


plt.figure(figsize=(12,6))
sns.boxplot(data=df_clean, palette="coolwarm")
plt.title("After Outlier Removal", fontsize=16, fontweight='bold')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()




# OBJECTIVE 4:
# To build a Machine Learning model for prediction.

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X = df[['gdp_per_capita ($)']]
y = df['suicides_no']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)


# OBJECTIVE 5:
# To evaluate model performance using MSE and R² score.

from sklearn.metrics import mean_squared_error, r2_score

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("MSE:", mse)
print("R2 Score:", r2)
