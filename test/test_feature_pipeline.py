import pytest
from pyspark.sql import SparkSession
from src.feature_pipeline import FeaturePipeline


@pytest.fixture(scope="session")
def spark():
    spark = (
        SparkSession.builder
        .appName("test_feature_pipeline")
        .master("local[1]")
        .getOrCreate()
    )
    yield spark
    spark.stop()


def test_generate_movie_features(spark):
    data = [
        (1, 10, 4.0),
        (2, 10, 5.0),
        (3, 11, 3.0),
    ]
    df = spark.createDataFrame(data, ["userId", "movieId", "rating"])

    pipeline = FeaturePipeline(spark)
    movie_features = pipeline.generate_movie_features(df)

    rows = {row["movieId"]: row for row in movie_features.collect()}

    assert rows[10]["movie_avg_rating"] == pytest.approx(4.5)
    assert rows[10]["movie_rating_count"] == 2
    assert rows[11]["movie_avg_rating"] == pytest.approx(3.0)
    assert rows[11]["movie_rating_count"] == 1


def test_generate_user_features(spark):
    data = [
        (1, 10, 4.0),
        (1, 11, 5.0),
        (2, 10, 3.0),
    ]
    df = spark.createDataFrame(data, ["userId", "movieId", "rating"])

    pipeline = FeaturePipeline(spark)
    user_features = pipeline.generate_user_features(df)

    rows = {row["userId"]: row for row in user_features.collect()}

    assert rows[1]["user_avg_rating"] == pytest.approx(4.5)
    assert rows[1]["user_rating_count"] == 2
    assert rows[2]["user_avg_rating"] == pytest.approx(3.0)
    assert rows[2]["user_rating_count"] == 1