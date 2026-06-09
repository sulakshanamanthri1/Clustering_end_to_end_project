import seaborn as sns
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


def load_data():
    return sns.load_dataset("penguins")


def preprocess_data(df):

    df = df.dropna()

    features = [
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g"
    ]

    X = df[features]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled, df


def train_and_save_model(X_scaled):

    model = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    joblib.dump(
        model,
        "models/kmeans_model.pkl"
    )


def load_model():

    return joblib.load(
        "models/kmeans_model.pkl"
    )