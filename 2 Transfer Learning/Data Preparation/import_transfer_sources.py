"""Import three shared raw datasets once; rebuild indices locally thereafter."""
import argparse
import json
from pathlib import Path
import shutil

from prepare_transfer_data import RAW, SOURCES, prepare


def import_sources(source, name):
    src = source / SOURCES[name]
    dest = RAW / name
    book, = src.glob('VOCs*.xlsx')
    labels = src / 'prepared_data/adsorption_data.json'
    files = {dest / 'source' / p.name: p for p in (book, labels)}
    crystals = '合金晶面' if name == 'alloy_vocs' else '合金'
    for row in json.loads(labels.read_text(encoding='utf-8'))['data']:
        for kind, folder in [('crystal', crystals), ('molecule', 'VOC')]:
            filename = row[kind + '_name'] + '.cif'
            if Path(filename).name != filename:
                raise ValueError(filename)
            files[dest / (kind + 's') / filename] = src / 'Model' / folder / filename
    for target, original in files.items():
        if target.exists() and original.read_bytes() != target.read_bytes():
            raise FileExistsError(target)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Historical project root, only needed for initial import')
    args = parser.parse_args()
    for name in SOURCES:
        if args.source:
            import_sources(args.source, name)
        prepare(name)
