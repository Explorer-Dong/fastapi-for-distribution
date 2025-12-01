import mimetypes
import os

import boto3
from botocore.config import Config


class GcsUploader:
    def __init__(self):
        self.GCS_ENDPOINT_URL = os.getenv("GCS_ENDPOINT")
        self.client = boto3.client(
            "s3",
            aws_access_key_id=os.getenv("GCS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("GCS_SECRET_ACCESS_KEY"),
            endpoint_url=self.GCS_ENDPOINT_URL,
            region_name="auto",
            config=Config(
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
                max_pool_connections=100
            ),
        )

    def upload_file(self, local_file_path, s3_file_key):
        GCS_BUCKET_NAME = os.getenv("GCS_BUCKET_NAME")
        content_type, _ = mimetypes.guess_type(local_file_path)
        if content_type is None:
            content_type = 'application/octet-stream'
        extra_args = {'ContentType': content_type, 'ContentEncoding': 'utf-8'}
        self.client.upload_file(local_file_path, GCS_BUCKET_NAME, s3_file_key, ExtraArgs=extra_args)
        return f"{self.GCS_ENDPOINT_URL}/{GCS_BUCKET_NAME}/{s3_file_key}"


class S3Uploader:
    def __init__(self):
        self.S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT")
        self.client = boto3.client(
            "s3",
            aws_access_key_id=os.getenv("S3_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("S3_SECRET_ACCESS_KEY"),
            endpoint_url=self.S3_ENDPOINT_URL,
            region_name="auto",
            config=Config(s3={"addressing_style": "virtual", "signature_version": "s3v4"}, max_pool_connections=100),
        )

    def upload_file(self, local_file_path, s3_file_key):
        S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME")
        # Guess the content type based on the file's extension
        content_type, _ = mimetypes.guess_type(local_file_path)
        # Set default content type if mimetype couldn't be determined
        if content_type is None:
            content_type = 'application/octet-stream'
        extra_args = {'ContentType': content_type, 'ACL': 'public-read', 'ContentEncoding': 'utf-8'}
        self.client.upload_file(local_file_path, S3_BUCKET_NAME, s3_file_key, ExtraArgs=extra_args)
        return f"{self.S3_ENDPOINT_URL}/{S3_BUCKET_NAME}/{s3_file_key}"


def upload_file(local_file_path, s3_file_key):
    OBJECT_STORAGE_SOURCE = os.getenv("OBJECT_STORAGE_SOURCE", "gcs")
    if OBJECT_STORAGE_SOURCE == 'gcs':
        gcs_uploader = GcsUploader()
        return gcs_uploader.upload_file(local_file_path, s3_file_key)
    elif OBJECT_STORAGE_SOURCE == 's3':
        s3_upload = S3Uploader()
        return s3_upload.upload_file(local_file_path, s3_file_key)
    else:
        return local_file_path


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    url = upload_file(
        local_file_path="/codespace/generate_results/t2v_20251126-134201_f26375d2/video.mp4",
        s3_file_key="video/test_upload.mp4"
    )
    print(url)
