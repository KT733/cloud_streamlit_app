import boto3
import os
from utils.logger import get_logger

logger = get_logger()

def list_models(bucket: str, prefix: str) -> list[str]:
    """
    Lists all .pkl model files in a specified S3 bucket and prefix.

    Args:
        bucket (str): Name of the S3 bucket.
        prefix (str): Prefix path within the bucket to filter files.

    Returns:
        list[str]: List of keys (paths) to model files ending with '.pkl'.
    """
    s3 = boto3.client("s3")
    try:
        response = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
        keys = [
            obj["Key"] for obj in response.get("Contents", [])
            if obj["Key"].endswith(".pkl")
        ]
        logger.info(f"Found {len(keys)} model(s) in {bucket}/{prefix}")
        return keys
    except Exception as e:
        logger.error(f"Error listing models in bucket '{bucket}' with prefix '{prefix}': {e}")
        return []

def download_model(bucket: str, key: str, local_path: str) -> str | None:
    """
    Downloads a model file from S3 to the specified local path.

    Args:
        bucket (str): Name of the S3 bucket.
        key (str): S3 key (path) to the model file.
        local_path (str): Local file path where the model should be saved.

    Returns:
        str | None: Path to the downloaded model file, or None if failed.
    """
    s3 = boto3.client("s3")
    try:
        # Ensure the local directory exists
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        
        # Download the file from S3
        s3.download_file(bucket, key, local_path)
        logger.info(f"Model downloaded successfully: s3://{bucket}/{key} → {local_path}")
        return local_path
    except Exception as e:
        logger.error(f"Error downloading model from s3://{bucket}/{key} to {local_path}: {e}")
        return None