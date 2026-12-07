import streamlit as st
from finder_pages import page_data_charts, page_find_laptop, page_price_check

st.set_page_config(page_title="Smart Laptop Recommendation Assistant", layout="wide")
st.sidebar.title("Laptop Assistant")
page = st.sidebar.radio("Page", ["Find Laptop", "Data Charts", "Price Check"])

if page == "Find Laptop":
    page_find_laptop()
elif page == "Data Charts":
    page_data_charts()
else:
    page_price_check()