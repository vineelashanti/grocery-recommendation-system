import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

st.title("🛒 Grocery Recommendation System")


df = pd.read_csv("grocery_data.csv")


products = df.drop_duplicates("product")[["product","price"]]
product_prices = dict(zip(products["product"], products["price"]))


matrix = df.assign(value=1).pivot_table(
    index='product',
    columns='user_id',
    values='value',
    fill_value=0
)


similarity = cosine_similarity(matrix)

similarity_df = pd.DataFrame(
    similarity,
    index=matrix.index,
    columns=matrix.index
)


if "cart" not in st.session_state:
    st.session_state.cart = []

st.subheader("🛍 Select Grocery Items")

selected_items = st.multiselect(
    "Choose items",
    products["product"]
)

if st.button("Add to Cart"):
    st.session_state.cart = selected_items.copy()


if st.session_state.cart:

    st.subheader("🧺 Items in Cart")

    total_cost = 0

    for item in st.session_state.cart:
        price = product_prices[item]
        total_cost += price
        st.write(f"{item} - ₹{price}")

    st.write("### Total Cost: ₹", total_cost)

    
    recommendations = {}

    for item in st.session_state.cart:

        similar_items = similarity_df[item].sort_values(ascending=False)[1:4]

        for product in similar_items.index:
            if product not in st.session_state.cart:
                recommendations[product] = recommendations.get(product,0) + similar_items[product]

    sorted_rec = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)

    st.subheader("⭐ Recommended Items")

    for product, score in sorted_rec[:5]:
        st.write(f"{product} - ₹{product_prices[product]}")