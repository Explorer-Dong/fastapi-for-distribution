"""
下载指定 Bucket 的 training_videos/ 目录下的全部对象到本地。

用法示例：
  默认下载到当前目录的 training_videos_download/：
    python download_training_videos.py

  指定本地保存目录：
    python download_training_videos.py --dest "C:\\Users\\22441\\Desktop\\vedio_download"

  指定 Bucket 或前缀：
    python download_training_videos.py --bucket agnes-train-data-test --prefix training_videos/ --dest ".\\tv_dl"
"""

import argparse
import os

import boto3
from botocore.config import Config

# 与现有脚本保持一致的 GCS S3 访问配置
GCS_ACCESS_KEY_ID = os.getenv("GCS_ACCESS_KEY_ID")
GCS_SECRET_ACCESS_KEY = os.getenv("GCS_SECRET_ACCESS_KEY")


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


def ensure_prefix(prefix: str) -> str:
    """规范化前缀为以斜杠结尾"""
    prefix = prefix.strip()
    if not prefix.endswith("/"):
        prefix += "/"
    return prefix


# 新增：清洗 Windows 本地文件名片段
def sanitize_windows_path_component(name: str) -> str:
    import re
    invalid = r'[<>:"/\\|?*\x00-\x1F]'
    name = re.sub(invalid, "_", name)
    name = name.rstrip(" .")
    reserved = {
        "CON", "PRN", "AUX", "NUL",
        "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
        "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    }
    if name.upper() in reserved:
        name = "_" + name
    base, ext = os.path.splitext(name)
    max_len = 255
    if len(name) > max_len:
        keep = max_len - len(ext)
        name = base[:max(1, keep)] + ext
    return name or "_"


# 新增：长路径前缀与目录创建
def to_long_path_if_needed(path: str) -> str:
    abs_path = os.path.abspath(path)
    if len(abs_path) >= 240 and not abs_path.startswith("\\\\?\\"):
        return "\\\\?\\" + abs_path
    return abs_path


def ensure_parent_dir(path: str):
    # 目录创建用不带 \\?\ 的标准绝对路径更稳妥
    std_abs = os.path.abspath(path)
    os.makedirs(os.path.dirname(std_abs), exist_ok=True)


def download_all(bucket: str, prefix: str, dest_dir: str):
    """下载指定前缀下的所有对象到本地目录，保留层级结构"""
    client = create_gcs_client()
    prefix = ensure_prefix(prefix)
    
    os.makedirs(dest_dir, exist_ok=True)
    
    print("\n" + "=" * 80)
    print(f"下载 Bucket: {bucket}")
    print(f"下载前缀: {prefix}")
    print(f"本地目标目录: {os.path.abspath(dest_dir)}")
    print("=" * 80 + "\n")
    
    total_files = 0
    total_bytes = 0
    
    token = None
    while True:
        params = {"Bucket": bucket, "Prefix": prefix}
        if token:
            params["ContinuationToken"] = token
        
        try:
            resp = client.list_objects_v2(**params)
        except Exception as e:
            print(f" 列举对象失败: {e}")
            return
        
        contents = resp.get("Contents", [])
        if not contents and not resp.get("IsTruncated"):
            print(" 未找到任何文件（请检查前缀是否正确）")
            break
        
        for obj in contents:
            key = obj.get("Key", "")
            size = obj.get("Size", 0)
            
            # 跳过“目录标记”对象或空 key
            if not key or key.endswith("/") or key == prefix:
                continue
            
            # 逐片段清洗相对路径
            rel_key = key[len(prefix):]
            parts = [sanitize_windows_path_component(p) for p in rel_key.split("/")]
            safe_rel = os.path.join(*parts)
            local_path = os.path.join(dest_dir, safe_rel)
            
            # 先确保父目录存在
            ensure_parent_dir(local_path)
            
            # 如果本地已有且大小一致，则跳过
            if os.path.exists(local_path) and os.path.getsize(local_path) == size:
                print(f"↺ 跳过（已存在且大小匹配）: {key}")
                continue
            
            # 处理长路径（供下载目标）
            target_path = to_long_path_if_needed(local_path)
            
            try:
                # 首选高效下载
                client.download_file(bucket, key, target_path)
            except Exception:
                # 降级：流式读取
                try:
                    obj_body = client.get_object(Bucket=bucket, Key=key)["Body"]
                    with open(to_long_path_if_needed(local_path), "wb") as f:
                        while True:
                            chunk = obj_body.read(8 * 1024 * 1024)
                            if not chunk:
                                break
                            f.write(chunk)
                except Exception as e2:
                    print(f" × 下载失败: {key} -> {local_path}，原因: {e2}")
                    continue
            
            total_files += 1
            total_bytes += size
            print(f"↓ 已下载: {key}  ->  {local_path}  ({size:,} bytes)")
        
        if resp.get("IsTruncated"):
            token = resp.get("NextContinuationToken")
        else:
            break
    
    print("\n" + "=" * 80)
    print(f"✅ 下载完成，文件数: {total_files}, 总大小: {total_bytes:,} bytes")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="下载 Bucket 的 training_videos/ 目录下所有对象到本地",
    )
    parser.add_argument(
        "--bucket",
        type=str,
        default="agnes-train-data-test",
        help="Bucket 名称，默认：agnes-train-data-test",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="training_videos/",
        help="要下载的前缀（目录），默认：training_videos/",
    )
    parser.add_argument(
        "--dest",
        type=str,
        default="training_videos_download",
        help="本地保存目录，默认：training_videos_download",
    )
    args = parser.parse_args()
    
    download_all(args.bucket, args.prefix, args.dest)


if __name__ == "__main__":
    main()
