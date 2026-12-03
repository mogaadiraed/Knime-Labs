"""Download the three datasets of the KNIME AI Part 3 lab into C:\\knime-lab-data (the folder the workflows read).

    python get_data.py                      all three datasets
    python get_data.py bbc fashion          only some (bbc | fashion | flowers)
    python get_data.py --to D:\\elsewhere    other target folder (then re-point node 1 of each workflow)

Needs Python 3.6+ with numpy, e.g. the knime_dl_keras environment (see Criticalreadme.txt).
Downloaded archives are deleted at the end; only the files the workflows read are kept (about 390 MB).

    C:\\knime-lab-data\\task1\\bbc-text.csv                       2,225 rows (category, text)    BBC News
    C:\\knime-lab-data\\task2\\fashion-mnist_train.csv            60,000 x 785 (label, pixel1..784)  Fashion-MNIST
    C:\\knime-lab-data\\task2\\fashion-mnist_test.csv             10,000 x 785
    C:\\knime-lab-data\\task3\\flower_photos\\<class>\\*.jpg         3,670 photos, 5 classes          TF Flowers
"""
import csv
import gzip
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

SOURCES = {
    'bbc': 'http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip',             # Greene & Cunningham, ICML 2006
    'fashion': 'https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/',   # MIT licence
    'flowers': 'https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz',  # CC-BY 2.0
}


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f'  download {url}', flush=True)
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (dataset-fetch)'})
    part = dest.with_name(dest.name + '.part')
    with urllib.request.urlopen(req, timeout=120) as r, open(part, 'wb') as f:
        shutil.copyfileobj(r, f, 1 << 20)
    part.replace(dest)
    return dest


def bbc(out, dl):
    """BBC News: one .txt per article in <category>/ -> one CSV row per article, text on one line."""
    z = fetch(SOURCES['bbc'], dl / 'bbc-fulltext.zip')
    rows = []
    with zipfile.ZipFile(z) as zf:
        for name in sorted(zf.namelist()):
            parts = name.split('/')
            if len(parts) == 3 and parts[2].endswith('.txt'):
                raw = zf.read(name)
                try:
                    text = raw.decode('utf-8')
                except UnicodeDecodeError:
                    text = raw.decode('latin-1')
                rows.append((parts[1], ' '.join(text.split())))
    target = out / 'task1' / 'bbc-text.csv'
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['category', 'text'])
        w.writerows(rows)
    print(f'  -> {target}: {len(rows)} rows')


def fashion(out, dl):
    """Fashion-MNIST: the 4 original idx files -> 2 CSVs in the Kaggle layout (label, pixel1..pixel784)."""
    names = ['train-images-idx3-ubyte', 'train-labels-idx1-ubyte', 't10k-images-idx3-ubyte', 't10k-labels-idx1-ubyte']
    files = {n: fetch(SOURCES['fashion'] + n + '.gz', dl / (n + '.gz')) for n in names}

    def idx(path, offset):
        with gzip.open(path, 'rb') as f:
            return np.frombuffer(f.read(), dtype=np.uint8, offset=offset)

    header = 'label,' + ','.join(f'pixel{i}' for i in range(1, 785))
    for split, img, lab in [('train', names[0], names[1]), ('test', names[2], names[3])]:
        x = idx(files[img], 16).reshape(-1, 784)
        y = idx(files[lab], 8)
        assert len(x) == len(y)
        target = out / 'task2' / f'fashion-mnist_{split}.csv'
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(target, np.column_stack([y, x]), fmt='%d', delimiter=',', header=header, comments='')
        print(f'  -> {target}: {len(y)} rows')


def flowers(out, dl):
    """TF Flowers: flower_photos/<daisy|dandelion|roses|sunflowers|tulips>/*.jpg."""
    t = fetch(SOURCES['flowers'], dl / 'flower_photos.tgz')
    dest = out / 'task3'
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(t, 'r:gz') as tf:
        if hasattr(tarfile, 'data_filter'):
            tf.extractall(dest, filter='data')
        else:                                                     # older Python: check paths by hand
            for m in tf.getmembers():
                assert not (m.name.startswith(('/', '\\')) or '..' in Path(m.name).parts), m.name
            tf.extractall(dest)
    n = sum(1 for p in (dest / 'flower_photos').glob('*/*.jpg'))
    print(f'  -> {dest / "flower_photos"}: {n} images')


def main(argv):
    out = Path(r'C:\knime-lab-data')
    if '--to' in argv:
        i = argv.index('--to')
        out = Path(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    which = argv or ['bbc', 'fashion', 'flowers']
    dl = out / '_downloads'
    for name in which:
        print(f'[{name}]', flush=True)
        {'bbc': bbc, 'fashion': fashion, 'flowers': flowers}[name](out, dl)
    shutil.rmtree(dl, ignore_errors=True)
    print('done')


if __name__ == '__main__':
    main(sys.argv[1:])
