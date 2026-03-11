import pandas as pd
import seaborn as sns
import matplotlib.pyplot as pit
from sklearn.preprocessing import StandardScaler

#Cargar Datos
df = pd.read_csv("train.csv")

#Exploracion inicial
print(df.head())
print(df.dtypes)
print(df.describe())

#Identificacion de problemas
print("\nValores faltantes por columnas:")
print(df.isnull().sum())

#Visualizacion de outliers
sns.boxenplot(x=df["Fare"])

#Limpieza de datos
#Reñemplazo de valores faltantes
df["Age"] = df["Age"].fillna(df["Age"].median())
#Reemplazo de valores faltantes en "Embarked" con la moda
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
#eliminacion de columnas irrelevantes
df.drop(columns=["PassengerId","Name","Ticket","Cabin"], inplace=True)

#Convertir ctegoricos a numericos
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

#Normalizacion de columnas numericas
num_cols =["Age","Fare"]
scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

print("\nDatos limpios y preprocesados:")
print(df.head())