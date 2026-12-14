import pandas as pd 
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

df = pd.read_csv('/content/movie_recommendation_knn.csv')

print(df.isnull().sum())
print((df.isnull().mean())*100)
print(df.duplicated().sum())

df= pd.get_dummies(df, columns=['genre'], dtype=int)
print(df.columns)

scale = StandardScaler()

numerical_cols = ['release_year','imdb_rating','runtime_min']

df[numerical_cols] = scale.fit_transform(df[numerical_cols])

movie_info = df['movie_title']

x = df.drop('movie_title', axis=1)

model = NearestNeighbors(n_neighbors=6, metric='euclidean')

model.fit(x)

movie_name = input('Enter movie name : ')

if movie_name not in movie_info.values:
    print("Movie not found!")

else:
    movie_index = movie_info[movie_info == movie_name].index[0]

    distances, indices = model.kneighbors([x.iloc[movie_index]])

    for i in indices[0][1:]:
        print(movie_info.iloc[i])