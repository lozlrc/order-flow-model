#!/bin/sh
# Download one full NASDAQ TotalView-ITCH 5.0 day into data/ and unpack it.
#   scripts/fetch_day.sh 07302019.NASDAQ_ITCH50.gz      (3.4 GB, 8 GB unpacked)
# File names and sizes: https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/
set -eu
[ $# -eq 1 ] || { echo "usage: $0 <file name from the listing, ending in .gz>" >&2; exit 2; }
case "$1" in *.gz) ;; *) echo "expected a .gz file name" >&2; exit 2 ;; esac
cd "$(dirname "$0")/.."
mkdir -p data
curl --fail --location --continue-at - --output "data/$1" "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/$1"
gzip -t "data/$1"
gunzip -kf "data/$1"
ls -lh data
