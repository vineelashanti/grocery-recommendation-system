import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


df = pd.read_csv('grocery_data.csv')


product_user_matrix = df.pivot_table(index='product', columns='user_id', values='purchase_count', fill_value=0)


similarity_matrix = pd.DataFrame(
    cosine_similarity(product_user_matrix),
    index=product_user_matrix.index,
    columns=product_user_matrix.index
)


def recommend_similar_items(product):
    if product not in similarity_matrix.index:
        return []
    sim_scores = similarity_matrix.loc[product].drop(product)  # Remove self-similarity
    top_similar = sim_scores.sort_values(ascending=False).head(3)
    return list(top_similar.index)
