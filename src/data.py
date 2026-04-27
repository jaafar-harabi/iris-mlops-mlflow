from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, TEST_SIZE


def load_training_data():
    iris = load_iris(as_frame=True)

    X = iris.data
    y = iris.target

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )