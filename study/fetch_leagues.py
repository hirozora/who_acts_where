"""Download fixed-commit StatsBomb event JSON for the two previously uncached leagues."""
from pathlib import Path
import sys, json, gzip
from concurrent.futures import ThreadPoolExecutor
ROOT = Path(__file__).resolve().parent
from sb_download import REV, fetch


def main():
    for country, comp in [('ita', 12), ('esp', 11)]:
        folder = ROOT/'raw'/REV/country
        (folder/'events').mkdir(parents=True, exist_ok=True)
        fetch(f'matches/{comp}/27', folder/'fixtures.json.gz')
        with gzip.open(folder/'fixtures.json.gz') as stream:
            fixtures = json.load(stream)
        assert len(fixtures) == len({r['match_id'] for r in fixtures}) == 380
        def event(row):
            mid = row['match_id']
            fetch(f'events/{mid}', folder/'events'/f'{mid}.json.gz')
        with ThreadPoolExecutor(12) as workers:
            for n, _ in enumerate(workers.map(event, fixtures), 1):
                if n % 20 == 0:
                    print(country, n, flush=True)

if __name__ == '__main__':
    main()
