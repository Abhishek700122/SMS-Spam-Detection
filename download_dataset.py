"""Download the UCI SMS Spam Collection dataset."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DATA_DIR = Path(__file__).parent / "data"
DATA_FILE = DATA_DIR / "SMSSpamCollection"

def main():
    DATA_DIR.mkdir(exist_ok=True)
    if DATA_FILE.exists():
        print(f"Dataset already exists: {DATA_FILE}")
        return
    print("Downloading the SMS Spam Collection from the UCI repository...")
    with urlopen(URL, timeout=60) as response:
        archive_bytes = response.read()
    with ZipFile(BytesIO(archive_bytes)) as archive:
        member = next((n for n in archive.namelist()
                       if n.endswith("SMSSpamCollection")), None)
        if member is None:
            raise FileNotFoundError("SMSSpamCollection was not found in the archive.")
        DATA_FILE.write_bytes(archive.read(member))
    print(f"Saved dataset to: {DATA_FILE}")

if __name__ == "__main__":
    main()
