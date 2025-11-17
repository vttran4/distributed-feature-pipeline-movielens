from typing import Optional

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import avg, count, col

from .utils import get_logger


class FeaturePipeline:
    """
    Simple feature engineering pipeline for MovieLens-style rating data.

    Expected rating schema:
      - userId (int)
      - movieId (int)
      - rating (float/double)
      - timestamp (long/int)  [optional]
    """

    def __init__(self, spark: SparkSession, logger_name: str = "FeaturePipeline"):
        self.spark = spark
        self.logger = get_logger(logger_name)

    def load_ratings(self, path: str, fmt: str = "csv", header: bool = True) -> DataFrame:
        """
        Load ratings data from disk.

        :param path: Path to input file(s)
        :param fmt:  File format, e.g. "csv" or "parquet"
        """
        self.logger.info(f"Loading ratings from {path} as {fmt}...")
        if fmt == "csv":
            df = (
                self.spark.read
                .option("header", str(header).lower())
                .option("inferSchema", "true")
                .csv(path)
            )
        else:
            df = self.spark.read.format(fmt).load(path)

        self.logger.info(f"Loaded {df.count()} rows with columns: {df.columns}")
        return df

    def generate_movie_features(self, ratings_df: DataFrame) -> DataFrame:
        """
        Aggregate ratings at movie level: average rating & rating count.
        """
        self.logger.info("Generating movie-level features...")

        required_cols = {"movieId", "rating"}
        missing = required_cols - set(ratings_df.columns)
        if missing:
            raise ValueError(f"Missing required columns for movie features: {missing}")

        movie_features = (
            ratings_df
            .groupBy("movieId")
            .agg(
                avg(col("rating")).alias("movie_avg_rating"),
                count("*").alias("movie_rating_count"),
            )
        )

        self.logger.info(
            f"Generated movie features for {movie_features.count()} movies."
        )
        return movie_features

    def generate_user_features(self, ratings_df: DataFrame) -> DataFrame:
        """
        Aggregate ratings at user level: average rating & rating count.
        """
        self.logger.info("Generating user-level features...")

        required_cols = {"userId", "rating"}
        missing = required_cols - set(ratings_df.columns)
        if missing:
            raise ValueError(f"Missing required columns for user features: {missing}")

        user_features = (
            ratings_df
            .groupBy("userId")
            .agg(
                avg(col("rating")).alias("user_avg_rating"),
                count("*").alias("user_rating_count"),
            )
        )

        self.logger.info(
            f"Generated user features for {user_features.count()} users."
        )
        return user_features

    def save_parquet(
        self,
        df: DataFrame,
        output_path: str,
        mode: str = "overwrite",
        partition_by: Optional[str] = None,
    ) -> None:
        """
        Save a DataFrame in Parquet format.

        :param df:          Spark DataFrame to save
        :param output_path: Destination path
        :param mode:        Save mode (default: overwrite)
        :param partition_by: Optional column name to partition by
        """
        self.logger.info(f"Writing DataFrame to {output_path} in Parquet format...")
        writer = df.write.mode(mode)
        if partition_by is not None:
            writer = writer.partitionBy(partition_by)
        writer.parquet(output_path)
        self.logger.info("Write complete.")