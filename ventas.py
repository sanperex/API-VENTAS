import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

datos = {
    "clientes": [2, 4, 6, 8, 10],
    "ventas": [100000, 150000, 200000, 250000, 300000],
}

df = pd.DataFrame(datos)
print(df)

# Identificación de variables
x = df[["clientes"]]  # variable independiente
y = df["ventas"]  # dato a predecir

modelo = LinearRegression()  # modelo a emplear
modelo.fit(x, y)  # entrenar modelo

print("Pendiente:", modelo.coef_[0])
print("Intercepto:", modelo.intercept_)

# Prueba de predicción
nuevo_dato = pd.DataFrame({"clientes": [12]})
print("Ventas estimadas:", modelo.predict(nuevo_dato)[0])

# Guardar el modelo entrenado
joblib.dump(modelo, "modelo.pkl")
print("Modelo guardado en modelo.pkl")
