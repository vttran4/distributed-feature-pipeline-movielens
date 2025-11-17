from pyspark.sql import SparkSession
import logging


def get_spark(app_name: str = "feature_pipeline") -> SparkSession:
    """
    Create and return a SparkSession with local settings (scales easily to cluster later).
    """
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .getOrCreate()
    )
    return spark


def get_logger(name: str = "pipeline") -> logging.Logger:
    """
    Return a configured logger for consistent logging.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger