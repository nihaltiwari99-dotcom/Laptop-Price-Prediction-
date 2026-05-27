import pandas as pd
df = pd.read_csv(r"C:\Users\NIHAL-PC\Desktop\archive\data.csv")

df = df.drop(['Unnamed: 0.1','Unnamed: 0','name'],axis=1)

#Removing GB from Ram through string function
df['Ram'] = df['Ram'].str.replace("GB","")
df['Ram'] = df['Ram'].astype(int)



#Function on ROM column removing GB and TB
def func(x):
    x = str(x)

    if "GB" in x:
        return int(x.split("G")[0])

    elif "TB" in x:
        return int(x.split("T")[0]) * 1000

    else:
        return int(x)

df['ROM'] = df['ROM'].apply(func)


def core(x):
    if isinstance(x, str):
        x = x.strip()

        # Case 1: "12 Cores (4P + 8E)"
        if "Cores" in x:
            return int(x.split("Cores")[0].strip())

        # Case 2: "Octa Core", "Quad Core", etc.
        if "Core" in x:
            DICT = {
                "Dual": 2,
                "Quad": 4,
                "Hexa": 6,
                "Octa": 8
            }

            for k, v in DICT.items():
                if k in x:
                    return v
        # Handles "20 Threads"
        elif "Threads" in x:
            return int(x.split("Threads")[0].strip()) // 2
    return None

df['CPU_Core'] = df['CPU'].apply(core)




THREADS_DICT = {
    "10 Cores": 10,
    "Octa Core (4P + 4E)": 12,
    "Octa Core": 16,
    "Quad Core": 8,
    "14 Cores (6P + 8E)": 20,
    "12 Cores": 24,
    "10 Cores (8P + 2E)": 10,
    "24 Cores (8P + 16E)": 32
}

def Threads(x):
    if isinstance(x, str):

        # Case 1: explicit Threads in string
        if "Threads" in x:
            parts = x.split(",")
            for part in parts:
                if "Threads" in part:
                    return int(part.replace("Threads", "").strip())

        # Case 2: dictionary mapping
        for k, v in THREADS_DICT.items():
            if k in x:
                return v

    return None

df['CPU_Threads'] = df['CPU'].apply(Threads)


#Feature extraction processor Brand
def pro_1(x):
  if "Intel" in x:
    return "Intel"
  if "MediaTek" in x:
    return "MediaTek"
  if "Apple" in x:
    return "Apple"
  if "AMD" in x or "Amd":
    return "AMD"
  else:
    return None
df['processor_brand'] = df['processor'].apply(pro_1)



#Feature extraction processor generation
def pro_2(x):
    if pd.isna(x):
        return None

    if "Gen" in x:
        x = x.replace("3rd", "3th").replace("2nd", "2th").replace("1st", "1th")
        a = x.split("th")
        return int(a[0])

    if "Celeron" in x:
        return "Celeron"
    if "Core i3" in x:
        return "i3"
    if "Core i7" in x:
        return "i7"
    if "Pentium" in x:
        return "Pentium"
    if "Apple M1" in x:
        return "M1"
    if "Apple M2" in x:
        return "M2"
    if "MediaTek" in x:
        return "MediaTek"
    if "Atom" in x:
        return "Atom"
    if "AMD" in x or "Amd" in x:
        return "Athlon"

    return "Celeron"

df['processor_generation'] = df['processor'].apply(pro_2)



s = ['AMD', 'Amd', 'Intel', 'Apple', 'MediaTek','intel']

def pro_3(x):
    if isinstance(x, str):
        for brand in s:
            if brand in x:
                return x.split(brand)[1].strip()

    return None

df['processor_model'] = df['processor'].apply(pro_3)


#Dropping processor and CPU from the data frame
df.drop(['processor', 'CPU'], axis=1, inplace=True)




#Label encoding all categorical columns and
#Importing pickle library to keep dictionary consist of key (Column name) and value type of (Encoding)

from sklearn.preprocessing import LabelEncoder
import pickle

label_encoders = {}

categorical_columns = [
    'brand',
    'ROM_type',
    'OS',
    'GPU',
    'processor_brand',
    'processor_generation',
    'processor_model',
    'Ram_type'
]

for cols in categorical_columns:

    df[cols] = df[cols].astype(str)

    le = LabelEncoder()

    df[cols] = le.fit_transform(df[cols])

    label_encoders[cols] = le

with open('label_encoders.pkl', "wb") as f:
    pickle.dump(label_encoders, f)





#Machine Learning Model
from sklearn.model_selection import train_test_split

X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.8, random_state=42
)

from sklearn.linear_model import LinearRegression

LR_model = LinearRegression()
LR_model.fit(X_train, y_train)

#Accuracy Metrics

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

y_pred = LR_model.predict(X_test)

# print("MAE:", mean_absolute_error(y_test, y_pred))
# print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
# print("R2 Score:", r2_score(y_test, y_pred))


# Saving our LR_model variable
with open("LR_model.pkl","wb") as f:
  pickle.dump(LR_model, f)


#Model Deployment
import streamlit as st
import pickle
import pandas as pd

#To apply app icon
st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon=r"C:\Users\NIHAL-PC\PycharmProjects\Laptop Price Prediction\laptop-svgrepo-com.png"
)

#load trained model
with open("LR_model.pkl","rb") as f:
  model = pickle.load(f)

#load the dictionary of label encoder
with open ("label_encoders.pkl","rb") as f:
  label_encoders = pickle.load(f)

st.title("LAPTOP PRICE PREDICTION")
st.write("Enter the details of the laptop")

brand_le = label_encoders['brand']
brand = st.selectbox('Brand',brand_le.inverse_transform(df['brand'].unique()))
spec_rating = st.slider('Specification Rating',60.0,90.0,75.0)
Ram = st.selectbox("RAM (GB)",[2,4,8,12,16,32,64])
ram_type_le = label_encoders['Ram_type']
Ram_type = st.selectbox('RAM Type',ram_type_le.inverse_transform(df['Ram_type'].unique()))
ROM = st.selectbox("ROM (GB)",[256,512,1000,2000])
rom_type_le = label_encoders['ROM_type']
ROM_type = st.selectbox('ROM Type',rom_type_le.inverse_transform(df['ROM_type'].unique()))
gpu_le = label_encoders['GPU']
GPU = st.selectbox('GPU',gpu_le.inverse_transform(df['GPU'].unique()))
display_size = st.slider('Display Size (Inches)',11.0,18.0,15.6)
resolution_width = st.slider('Resolution Width',1080,3840,1920)
resolution_height = st.slider('Resolution Height',768,3456,1080)
os_le = label_encoders['OS']
OS = st.selectbox('Operating System',os_le.inverse_transform(df['OS'].unique()))
warranty = st.selectbox('Warranty',[0,1,2,3])
CPU_Core = st.selectbox('CPU-cores',[6,2,12,8,10,4,14,24,5,16])
CPU_Threads = st.selectbox('CPU-threads',[12,  8,  4, 16,  2, 20, 32,  6, 24, 10])

processor_brand_le = label_encoders['processor_brand']
processor_brand = st.selectbox('Processor Brand',processor_brand_le.inverse_transform(df['processor_brand'].unique()))

processor_generation_le = label_encoders['processor_generation']
processor_generation = st.selectbox('Processor Generation',processor_generation_le.inverse_transform(df['processor_generation'].unique()))

processor_model_le = label_encoders['processor_model']
processor_model = st.selectbox('Processor Model',processor_model_le.inverse_transform(df['processor_model'].unique()))

if st.button('Predict Price'):
  # Encode categorical inputs using the loaded LabelEncoder
    encoded_brand = brand_le.transform([brand])[0]
    encoded_Ram_type = ram_type_le.transform([Ram_type])[0]
    encoded_ROM_type = rom_type_le.transform([ROM_type])[0]
    encoded_GPU = gpu_le.transform([GPU])[0]
    encoded_OS = os_le.transform([OS])[0]
    encoded_processor_brand = processor_brand_le.transform([processor_brand])[0]
    encoded_processor_generation = processor_generation_le.transform([processor_generation])[0]
    encoded_processor_model = processor_model_le.transform([processor_model])[0]

    # Create a DataFrame for prediction
    input_data = pd.DataFrame([[
        encoded_brand, spec_rating, Ram,
        encoded_Ram_type, ROM, encoded_ROM_type, encoded_GPU, display_size,
        resolution_width, resolution_height, encoded_OS, warranty,CPU_Core,CPU_Threads,encoded_processor_brand,
        encoded_processor_generation,encoded_processor_model
    ]],
    columns=['brand', 'spec_rating', 'Ram', 'Ram_type', 'ROM',
             'ROM_type', 'GPU', 'display_size', 'resolution_width',
             'resolution_height', 'OS', 'warranty','CPU_Core','CPU_Threads','processor_brand','processor_generation','processor_model'])

    # Make prediction
    prediction = model.predict(input_data)[0]
    st.success(f'Predicted Laptop Price: ₹{prediction:,.2f}')