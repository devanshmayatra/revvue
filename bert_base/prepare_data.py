"""Download the team's existing splits without creating new split assignments."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
from urllib.request import urlopen
import shutil
import argparse
import pyarrow.parquet as pq

BASE_URL = "https://github.com/devanshmayatra/revvue/releases/download/data-v1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--splits', nargs='+', choices=['train', 'val', 'test'], default=['train', 'val'])
    args = parser.parse_args()
    directory = (PROJECT_DIR / "data/prepared_data")
    directory.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        path = directory / f"{split}.parquet"
        if not path.exists():
            temporary = path.with_suffix(".parquet.part")
            print(f"Downloading {split}", flush=True)
            with urlopen(f"{BASE_URL}/{split}.parquet", timeout=120) as response:
                with temporary.open("wb") as output:
                    shutil.copyfileobj(response, output)
            pq.read_metadata(temporary)
            temporary.replace(path)
        metadata = pq.read_metadata(path)
        required = {"review_id", "text", "star_rating", "labels"}
        missing = required - set(pq.read_schema(path).names)
        if missing or metadata.num_rows == 0:
            raise ValueError(f"Invalid {path}: missing columns {missing}, rows {metadata.num_rows}")
        print(f"{path}: {metadata.num_rows:,} rows", flush=True)


if __name__ == "__main__":
    main()
