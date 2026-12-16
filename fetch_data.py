"""
Download all prices once and save them to data/ as a backup snapshot.

Run this on your laptop, then commit the data/ folder to GitHub:
    python fetch_data.py
    git add data && git commit -m "Update data snapshot" && git push

The app uses live Yahoo Finance data first and falls back to this snapshot,
so it still runs in the viva even if Yahoo Finance is slow or blocked.
"""
from utils.data import download_live, save_snapshot

if __name__ == "__main__":
    close, volume = download_live()
    save_snapshot(close, volume)
    print(f"Saved {close.shape[0]} days × {close.shape[1]} series "
          f"({close.index.min():%d-%b-%Y} → {close.index.max():%d-%b-%Y}) to data/")
    print(close.tail(3).round(2))
