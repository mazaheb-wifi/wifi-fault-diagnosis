import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="نظام تشخيص أعطال Wi-Fi", layout="centered")
st.title("📶 نظام ذكي لتشخيص أعطال شبكات Wi-Fi")
st.write("أدخلي مؤشرات أداء الشبكة للحصول على التشخيص التلقائي:")

@st.cache_resource
def load_model():
    return joblib.load("final_wifi_model.pkl")

try:
    bundle = load_model()
    model = bundle['model']
    imputer = bundle['imputer']
    label_encoder = bundle['label_encoder']
    feature_names = bundle['feature_names']
    st.sidebar.success("تم تحميل النموذج بنجاح!")
except Exception as e:
    st.error(f"حدث خطأ أثناء تحميل النموذج: {e}")
    st.stop()

st.subheader("📊 إدخال قياسات الشبكة")
col1, col2 = st.columns(2)

with col1:
    rssi = st.number_input("قوة الإشارة (RSSI in dBm)", value=-65.0, step=1.0)
    latency = st.number_input("التأخير (Latency in ms)", value=25.0, step=1.0)

with col2:
    packet_loss = st.number_input("فقدان الحزم (Packet Loss %)", value=0.0, step=0.5)
    jitter = st.number_input("التذبذب (Jitter in ms)", value=2.0, step=0.5)

if st.button("🔍 تشخيص العطل"):
    input_data = pd.DataFrame([[rssi, latency, packet_loss, jitter]], columns=feature_names)
    input_imputed = imputer.transform(input_data)
    prediction_numeric = model.predict(input_imputed)
    predicted_label = label_encoder.inverse_transform(prediction_numeric)[0]

    st.markdown("---")
    st.subheader("📌 نتيجة التشخيص:")
    if str(predicted_label).lower() in ['normal', 'سليم', 'طبيعي']:
        st.success(f"حالة الشبكة: **{predicted_label}** ✅")
    else:
        st.warning(f"نوع العطل المكتشف: **{predicted_label}** ⚠️")
