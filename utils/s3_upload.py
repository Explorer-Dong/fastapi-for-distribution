import os

import boto3
from botocore.config import Config
import mimetypes
from dotenv import load_dotenv

load_dotenv()

S3_ACCESS_KEY_ID=os.getenv("S3_ACCESS_KEY_ID")
S3_SECRET_ACCESS_KEY=os.getenv("S3_SECRET_ACCESS_KEY")
S3_ENDPOINT_URL=os.getenv("S3_ENDPOINT_URL")
S3_BUCKET_NAME=os.getenv("S3_BUCKET_NAME")


class S3Upload:
    def __init__(self):
        self.S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL")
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
        print(S3_BUCKET_NAME)
        # Guess the content type based on the file's extension
        content_type, _ = mimetypes.guess_type(local_file_path)
        # Set default content type if mimetype couldn't be determined
        if content_type is None:
            content_type = 'application/octet-stream'
        extra_args = {'ContentType': content_type, 'ACL': 'public-read', 'ContentEncoding': 'utf-8'}
        self.client.upload_file(local_file_path, S3_BUCKET_NAME, s3_file_key, ExtraArgs=extra_args)
        return f"{self.S3_ENDPOINT_URL}/{S3_BUCKET_NAME}/{s3_file_key}"


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    uploader = S3Upload()
    s3_url = uploader.upload_file(
        local_file_path="/codespace/generate_results/t2v_20251126-134201_f26375d2/video.mp4",
        s3_file_key="videos/test_upload.mp4"
    )
    print(s3_url)
