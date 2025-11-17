import argparse
import os

from src.utils import get_spark
from src.feature_pipeline import FeaturePipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description="Distributed feature engineering pipeline for MovieLens ratings."
    )
    parser.add_argument(
        "--input-path",
        required=True,
        help="Path to input ratings file(s) (e.g. ratings.csv).",
    )
    parser.add_argument(
        "--input-format",
        default="csv",
        choices=["csv", "parquet"],
        help="Input file format (default: csv).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where movie and user features will be saved as Parquet.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    spark = get_spark(app_name="movielens_feature_pipeline")
    pipeline = FeaturePipeline(spark)

    ratings_df = pipeline.load_ratings(
        path=args.input_path,
        fmt=args.input_format,
        header=True,
    )

    movie_features = pipeline.generate_movie_features(ratings_df)
    user_features = pipeline.generate_user_features(ratings_df)

    movie_out = os.path.join(args.output_dir, "movie_features")
    user_out = os.path.join(args.output_dir, "user_features")

    pipeline.save_parquet(movie_features, movie_out)
    pipeline.save_parquet(user_features, user_out)

    spark.stop()


if __name__ == "__main__":
    main()