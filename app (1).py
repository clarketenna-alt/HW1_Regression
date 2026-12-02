import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import sklearn

st.title('Предсказание цены машины')
with open('model.pickle', 'rb') as f:
    data = pickle.load(f)
model = data['model']
encoder = data['encoder']
cols = data['cols']
df = pd.read_csv('eda.csv')

st.header('Анализ данных')
fig, ax = plt.subplots()
ax.hist(df['selling_price'], bins=30)
ax.set_xlabel('selling_price')
st.pyplot(fig)
fig, ax = plt.subplots()
ax.scatter(df['max_power'], df['selling_price'], alpha=0.3)
ax.set_xlabel('max_power')
ax.set_ylabel('selling_price')
st.pyplot(fig)

st.header('Веса модели')
weights = pd.Series(model.named_steps['ridge'].coef_, index=data['columns'])
st.bar_chart(weights)

st.header('Введите данные машины')
year = st.number_input('Год выпуска', 1983, 2026, 2014)
km = st.number_input('Пробег', min_value=0, value=70000)
mileage = st.number_input('Км на литр', min_value=0.0, value=19.37)
engine = st.number_input('Объем двигателя CC', min_value=1, value=1248)
power = st.number_input('Мощность bhp', min_value=0.0, value=81.86)
values = {'year': year, 'km_driven': km, 'mileage': mileage, 'engine': engine, 'max_power': power}
for i, col in enumerate(cols):
    values[col] = st.selectbox(col, encoder.categories_[i])

if st.button('Предсказать цену'):
    X = pd.DataFrame([values])
    encoded = pd.DataFrame(encoder.transform(X[cols]), columns=encoder.get_feature_names_out(cols), index=X.index)
    X = pd.concat([X.drop(columns=cols), encoded], axis=1)
    X = X[data['columns']]
    prediction = model.predict(X)[0]
    st.write('Цена:', round(prediction, 2))
