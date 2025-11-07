"""
在 GCS Bucket 下创建一个目录（前缀），并可选递归上传本地文件夹内容（支持视频文件）。

用法示例：
  仅创建目录（前缀）：
    python create_bucket_video_dir.py --prefix training_videos/

  创建目录并上传本地文件夹：
    python create_bucket_video_dir.py --prefix training_videos/ --local "D:\\Videos\\ProjectA"

  指定 Bucket：
    python create_bucket_video_dir.py --bucket agnes-train-data-test --prefix training_videos/ --local "D:\\Videos\\ProjectA"
"""

import argparse
import mimetypes
import os

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from dotenv import load_dotenv

load_dotenv()


# 与现有脚本保持一致的 GCS S3 访问配置
GCS_ACCESS_KEY_ID = os.getenv("GCS_ACCESS_KEY_ID")
GCS_SECRET_ACCESS_KEY = os.getenv("GCS_SECRET_ACCESS_KEY")

TRAINING_PREFIX = "training_videos/"


def create_gcs_client():
    """创建 GCS 的 S3 兼容客户端"""
    return boto3.client(
        "s3",
        aws_access_key_id=GCS_ACCESS_KEY_ID,
        aws_secret_access_key=GCS_SECRET_ACCESS_KEY,
        endpoint_url="https://storage.googleapis.com",
        region_name="auto",
        config=Config(
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
            max_pool_connections=100,
        ),
    )


def ensure_prefix_marker(client, bucket: str, prefix: str):
    """创建目录标记对象（零字节对象，Key 为前缀本身），便于工具显示目录。"""
    if not prefix.endswith("/"):
        prefix += "/"
    client.put_object(Bucket=bucket, Key=prefix, Body=b"")
    print(f"✅ 已创建目录标记：{prefix}")


def guess_content_type(filepath: str) -> str:
    """根据扩展名推断 Content-Type，视频类型做常见映射。"""
    ct, _ = mimetypes.guess_type(filepath)
    if ct:
        return ct
    ext = os.path.splitext(filepath)[1].lower()
    video_map = {
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".mkv": "video/x-matroska",
        ".avi": "video/x-msvideo",
        ".wmv": "video/x-ms-wmv",
        ".flv": "video/x-flv",
        ".webm": "video/webm",
        ".m4v": "video/x-m4v",
        ".ts": "video/MP2T",
    }
    return video_map.get(ext, "application/octet-stream")


# 新增：将 import 与清洗函数移动到此处（在 upload_path 之前）
import re


def sanitize_object_key_component(name: str) -> str:
    # 去除控制字符与反斜杠
    name = re.sub(r'[\x00-\x1F\\]', "_", name)
    # 替换引号
    name = name.replace('"', "_").replace("'", "_")
    # 去掉尾随空格与点
    name = name.rstrip(" .")
    # 限制片段长度（按字节计），保留扩展名
    base, ext = os.path.splitext(name)
    max_bytes = 255
    b_base = base.encode("utf-8")
    b_ext = ext.encode("utf-8")
    if len(b_base) + len(b_ext) > max_bytes:
        keep = max_bytes - len(b_ext)
        base = b_base[:max(1, keep)].decode("utf-8", "ignore")
        name = base + ext
    return name or "_"


def object_exists_same_size(client, bucket: str, key: str, size: int) -> bool:
    try:
        head = client.head_object(Bucket=bucket, Key=key)
        return int(head.get("ContentLength", -1)) == int(size)
    except Exception:
        return False


def upload_path(client, bucket: str, local_path: str, dest_prefix: str, skip_existing: bool = False):
    """上传单个文件或递归上传文件夹到指定前缀。"""
    transfer_cfg = TransferConfig(
        multipart_threshold=8 * 1024 * 1024,
        max_concurrency=8,
        multipart_chunksize=8 * 1024 * 1024,
        use_threads=True,
    )
    
    if os.path.isfile(local_path):
        fname = os.path.basename(local_path)
        # 对文件名做片段清洗
        safe_fname = sanitize_object_key_component(fname)
        key = dest_prefix + safe_fname
        content_type = guess_content_type(local_path)
        size = os.path.getsize(local_path)
        
        # 新增：跳过云端已存在且大小一致的文件
        if skip_existing and object_exists_same_size(client, bucket, key, size):
            print(f"↺ 跳过（已存在且大小匹配）: {key}")
            return
        
        client.upload_file(
            Filename=local_path,
            Bucket=bucket,
            Key=key,
            ExtraArgs={"ContentType": content_type},
            Config=transfer_cfg,
        )
        print(f"↑ 已上传: {key}  ({size:,} bytes, Content-Type: {content_type})")
        return
    
    if not os.path.isdir(local_path):
        raise FileNotFoundError(f"本地路径不存在：{local_path}")
    
    uploaded_count = 0
    total_size = 0
    
    for root, _, files in os.walk(local_path):
        for fname in files:
            src = os.path.join(root, fname)
            rel = os.path.relpath(src, start=local_path)
            # 逐片段清洗（保持原有目录层级）
            parts = rel.split(os.sep)
            safe_parts = [sanitize_object_key_component(p) for p in parts]
            safe_rel = "/".join(safe_parts)
            key = dest_prefix + safe_rel
            content_type = guess_content_type(src)
            size = os.path.getsize(src)
            
            # 新增：跳过云端已存在且大小一致的文件
            if skip_existing and object_exists_same_size(client, bucket, key, size):
                print(f"↺ 跳过（已存在且大小匹配）: {key}")
                continue
            
            client.upload_file(
                Filename=src,
                Bucket=bucket,
                Key=key,
                ExtraArgs={"ContentType": content_type},
                Config=transfer_cfg,
            )
            
            uploaded_count += 1
            total_size += size
            print(f"↑ 已上传: {key}  ({size:,} bytes, Content-Type: {content_type})")
    
    print("\n" + "=" * 80)
    print(f"✅ 上传完成，文件数: {uploaded_count}, 总大小: {total_size:,} bytes")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="将文件或文件夹上传至 Bucket 的 training_videos/ 目录",
    )
    parser.add_argument(
        "--bucket",
        type=str,
        default="agnes-train-data-test",
        help="Bucket 名称，默认：agnes-train-data-test",
    )
    parser.add_argument(
        "--local",
        type=str,
        required=True,
        help="本地文件或文件夹路径",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="跳过云端已存在且大小一致的同名文件"
    )
    args = parser.parse_args()
    
    bucket = args.bucket
    local_path = args.local
    
    print("\n" + "=" * 80)
    print(f"目标 Bucket: {bucket}")
    print(f"目标目录前缀: {TRAINING_PREFIX}")
    print(f"本地路径: {local_path}")
    print("=" * 80 + "\n")
    
    client = create_gcs_client()
    ensure_prefix_marker(client, bucket, TRAINING_PREFIX)
    upload_path(client, bucket, local_path, TRAINING_PREFIX, skip_existing=args.skip_existing)


if __name__ == "__main__":
    main()
