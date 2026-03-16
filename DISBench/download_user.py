"""
Download images for specific user(s) from YFCC via AWS S3.

Usage:
    # Download one user
    python download_user.py --user-id 31058815@N00

    # Download multiple users
    python download_user.py --user-id 31058815@N00 47554402@N00

    # Custom paths
    python download_user.py --user-id 31058815@N00 \
        --photo-ids-path photo_ids --images-path images
"""
import argparse
import sys
from pathlib import Path
from download_images import download_photos_for_uid


def main():
    parser = argparse.ArgumentParser(description="Download images for specific user(s)")
    parser.add_argument("--user-id", nargs="+", required=True, help="User ID(s) to download")
    parser.add_argument("--photo-ids-path", type=str, default="photo_ids", help="Path to photo_ids directory")
    parser.add_argument("--images-path", type=str, default="images", help="Path to images output directory")
    parser.add_argument("--max-workers", type=int, default=16, help="Download threads")
    args = parser.parse_args()

    photo_ids_path = Path(args.photo_ids_path)
    images_path = Path(args.images_path)

    for uid in args.user_id:
        photo_ids_file = photo_ids_path / f"{uid}.txt"
        if not photo_ids_file.exists():
            print(f"Error: {photo_ids_file} not found, skipping {uid}")
            continue
        print(f"\n{'='*60}")
        print(f"Downloading user: {uid}")
        print(f"{'='*60}")
        download_photos_for_uid(uid, photo_ids_file, images_path, args.max_workers)

    print("\nDone!")


if __name__ == "__main__":
    main()
