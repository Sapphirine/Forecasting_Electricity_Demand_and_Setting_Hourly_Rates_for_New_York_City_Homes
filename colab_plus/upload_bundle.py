"""Upload a Colab bundle in small requests and verify its remote SHA-256 before extraction."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cli')
    parser.add_argument('session')
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    cli = [args.cli, '--auth=adc']
    with tempfile.TemporaryDirectory() as temp:
        chunks = []
        digest = hashlib.sha256()
        with args.archive.open('rb') as source:
            while block := source.read(8 * 2**20):
                digest.update(block)
                path = Path(temp) / f'e6893-piece-{len(chunks):05}'
                path.write_bytes(block)
                chunks.append(path)
        def upload(path):
            for attempt in range(3):
                p = subprocess.run([*cli, 'upload', '-s', args.session, str(path), '/content/'+path.name])
                if p.returncode == 0:
                    return
                time.sleep(2 ** attempt)
            p.check_returncode()
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(upload, chunks))
        remote = f"""
import hashlib, pathlib, shutil
archive = pathlib.Path('/content/e6893_colab_plus_bundle.tar.gz')
with archive.open('wb') as writer:
    for i in range({len(chunks)}):
        p = pathlib.Path('/content/e6893-piece-%05d' % i)
        with p.open('rb') as reader:
            shutil.copyfileobj(reader, writer)
with archive.open('rb') as source:
    assert hashlib.file_digest(source, 'sha256').hexdigest() == '{digest.hexdigest()}'
"""
        subprocess.run([*cli, 'exec', '-s', args.session, '--timeout', '180'], input=remote, text=True, check=True)


if __name__ == '__main__':
    main()
