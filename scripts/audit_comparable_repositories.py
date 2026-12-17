"""Recreate the electricity comparator screen and verify published, commit-pinned source files."""
import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

COURSE = Path(__file__).resolve().parents[1] / 'docs/course'
ENERGY_TAGS = {'electricity', 'electricity price', 'renewables', 'energy demand', 'consumer response', 'retail tariff'}
# The screen retrieves candidates. The archive report/metadata determines the actual application.
TERMS = re.compile(r'electricity|electrical (?:load|demand|power)|power (?:consumption|grids?|flow|demand|generation|systems?)|smart ?grid|smart ?meters?|\bEV charg|electric vehicle|energy (?:consumption|management|demand|arbitrage|efficienc|forecast|us(?:age|e)|pric)|(?:residential|household) (?:load|power|energy)|load forecast|solar (?:panel|irradian|power|energy|farm)|photovoltaic|wind (?:speed|power|turbine|farm)|renewable energy|day.ahead (?:price|market|purchas|load|pric)|demand response|wholesale (?:power|electricity|energy)|utility bills?|battery (?:schedul|storage)|time.of.use (?:tariff|pric)|peak.shaving', re.I)
POWER_PHRASES = re.compile(r'electricity (?:demand|forecast|pric|purchas|usage|use|consumpt|generation|market)|residential (?:load|power|energy|demand)|electr(?:ic|ical) (?:grid|load|utility|demand|generation)|load forecast|smart ?grid|smart ?meter|energy (?:demand|arbitrage|load forecast)|wind (?:power|generation|turbines?)|solar (?:irradian|power|panel)|photovoltaic|battery storage|ratepayer|electricity tariff|utility bills?|demand response|power flow|renewable (?:energy|power)|dynamic electricity|electric vehicle charging', re.I)
ENERGY_IDS = {'201412-48', '201412-75', '201512-64', '201612-87', '202005-25', '202112-8', '202205-7', '202312-12', '202412-26'}
ADJACENT = {'202412-10': 'EV station planning and vehicle prices', '201512-48': 'financial backtest from the prior report comparison'}


def rows(name):
    with (COURSE / name).open() as f:
        return list(csv.DictReader(f))


def screen(text_cache):
    text_by_id = defaultdict(dict)
    for path in text_cache.glob('*-*.txt'):
        pid, _, role = path.stem.rpartition('-')
        text_by_id[pid][role] = path
    if len(text_by_id) < 780:
        raise ValueError('Pass the text/ directory from the full course archive review.')
    selected = []
    for record in rows('project-inventory.csv'):
        pid, title = record['project_id'], record['catalog_title']
        files = text_by_id[pid]
        metadata = files['metadata'].read_text() if 'metadata' in files else ''
        text = ' '.join(path.read_text() for path in files.values())
        phrases = POWER_PHRASES.findall(re.sub(r'\s+', ' ', text))
        tags = (set(record['metadata_topics'].split(' | ')) | set(record['content_topics'].split(' | '))) & ENERGY_TAGS
        terms = set(word.lower() for word in TERMS.findall(title + ' ' + metadata))
        if not (tags or terms or len(phrases) >= 3 or len(set(map(str.lower, phrases))) >= 2 or pid in ADJACENT):
            continue
        if pid in ENERGY_IDS:
            decision = 'electricity application'
        elif pid in ADJACENT:
            decision = ADJACENT[pid]
        else:
            decision = 'other application; domain term appeared in text or related work'
        selected.append(dict(project_id=pid, title=title, metadata_or_title_hits=' | '.join(sorted(terms)),
                             archived_energy_tags=' | '.join(sorted(tags)), domain_phrase_occurrences=len(phrases),
                             decision=decision, registered_repository=record['registered_repository']))
    return sorted(selected, key=lambda row: row['project_id'])


def fetch_raw(url):
    with requests.Session() as session:
        retry = Retry(total=3, backoff_factor=0.5, status_forcelist=(429, 502, 503, 504))
        session.mount('https://', HTTPAdapter(max_retries=retry))
        response = session.get(url, timeout=40)
        response.raise_for_status()
        return response.content


def check_source(row):
    url = f"https://raw.githubusercontent.com/{row['repository']}/{row['commit']}/{quote(row['path'])}"
    data = fetch_raw(url)
    if hashlib.sha256(data).hexdigest() != row['sha256']:
        raise ValueError(f"Source mismatch for {url}")
    return row['repository']


def readme_matches(row):
    title = row['repository'].replace('-', ' ').replace('_', ' ')
    name_hits = sorted({w.lower() for w in TERMS.findall(title)})
    readme_hits = []
    if row['readme_url']:
        data = fetch_raw(row['readme_url'])
        if hashlib.sha256(data).hexdigest() != row['readme_sha256']:
            raise ValueError(f"README changed for {row['repository']}. Refresh the archive inventory before re-screening.")
        readme_hits = sorted({w.lower() for w in TERMS.findall(data.decode(errors='replace'))})
    return row['repository'], name_hits, readme_hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--text-cache', type=Path, help='Full extracted project text from review_course_projects.py')
    parser.add_argument('--screen-output', type=Path, help='Write the reproduced candidate table here')
    parser.add_argument('--check-readmes', action='store_true', help='Screen the verified available register of root READMEs and all 830 repository names')
    parser.add_argument('--check-sources', action='store_true', help='Re-download every reviewed source at its recorded commit')
    args = parser.parse_args()
    if not (args.text_cache or args.check_readmes or args.check_sources):
        parser.error('Choose --text-cache, --check-readmes or --check-sources.')
    if args.text_cache:
        selected = screen(args.text_cache)
        print('Screened catalog records:', len(rows('project-inventory.csv')), Counter(r['decision'] for r in selected))
        if args.screen_output:
            with args.screen_output.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(selected[0])); writer.writeheader(); writer.writerows(selected)
    with ThreadPoolExecutor(max_workers=6) as pool:
        if args.check_readmes:
            for title, name_hits, body_hits in pool.map(readme_matches, rows('public-repositories.csv')):
                if name_hits or body_hits:
                    print(title, ', '.join(name_hits), ', '.join(body_hits), sep='\t')
        if args.check_sources:
            repos = list(pool.map(check_source, rows('github-source-files.csv')))
            print(f'Verified {len(repos)} source files in {len(set(repos))} distinct repositories.')


if __name__ == '__main__':
    main()
