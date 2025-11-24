import os

import boto3
from botocore.config import Config
from dotenv import load_dotenv

load_dotenv()

GCP_ENDPOINT = os.getenv("GCP_ENDPOINT", "https://storage.googleapis.com")
GCP_BUCKET_DOMAIN = os.getenv("GCP_BUCKET_DOMAIN", "https://storage.googleapis.com")
GCP_BUCKET_NAME = os.getenv("GCP_DEFAULT_BUCKET_NAME", "")
GCP_ACCESS_KEY_ID = os.getenv("GCP_ACCESS_KEY_ID", "")
GCP_SECRET_ACCESS_KEY = os.getenv("GCP_SECRET_ACCESS_KEY", "")


class GcpUpload:
    def __init__(self):
        self.client = boto3.client(
            "s3",
            aws_access_key_id=GCP_ACCESS_KEY_ID,
            aws_secret_access_key=GCP_SECRET_ACCESS_KEY,
            endpoint_url=GCP_ENDPOINT,
            region_name="auto",
            config=Config(
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
                max_pool_connections=100
            ),
        )

    def upload_file(self, local_file_path, s3_file_key):
        content_type = 'video/mp4'
        with open(local_file_path, 'rb') as f:
            file_content = f.read()
        if file_content.startswith(b'\xff\xd8\xff'):
            content_type = 'image/jpeg'
        elif file_content.startswith(b'\x89PNG\r\n\x1a\n'):
            content_type = 'image/png'
        elif file_content.startswith(b'GIF87a') or file_content.startswith(b'GIF89a'):
            content_type = 'image/gif'
        elif file_content.startswith(b'RIFF') and b'WEBP' in file_content[:12]:
            content_type = 'image/webp'
        elif file_content.startswith(b'%PDF'):
            content_type = 'application/pdf'
        ExtraArgs = {'ContentType': content_type, 'ContentEncoding': 'utf-8'}
        self.client.upload_file(local_file_path, GCP_BUCKET_NAME, s3_file_key, ExtraArgs)
        return f"{GCP_BUCKET_DOMAIN}/{GCP_BUCKET_NAME}/{s3_file_key}"


if __name__ == "__main__":
    uploader = GcpUpload()
    gcs_url = uploader.upload_file("test/t2v_20251121-145136_25b8ab2e/video.mp4", "t2v_20251121_145136_25b8ab2e_video.mp4")
    print(gcs_url)
