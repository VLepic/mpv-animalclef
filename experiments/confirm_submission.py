"""Read back our scored Kaggle submission and check it against the local export."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def kaggle(*args):
    """The hand-in only supports reading existing competition results."""
    if not args or args[0] not in {'submissions', 'submission-download', 'submission-limits'}:
        raise ValueError('This archive only allows read-only Kaggle operations.')
    return subprocess.check_output(['kaggle', 'competitions', *map(str, args)], text=True, timeout=180)


def confirm(folder,ref):
    rows=json.loads(kaggle('submissions','animal-clef-26-zcu-fav','--format','json'))
    entry=next(row for row in rows if str(row['ref'])==str(ref))
    assert str(entry['status']).upper().endswith('COMPLETE')
    manifest=json.loads((folder/'manifest.json').read_text())
    filename=manifest.get('filename',entry['fileName'])
    assert Path(filename).name==filename and entry['fileName']==filename
    assert hashlib.sha256((folder/filename).read_bytes()).hexdigest()==manifest['sha256']
    with tempfile.TemporaryDirectory() as work:
        kaggle('submission-download',ref,'-p',work,'-q')
        files=[p for p in Path(work).rglob('*') if p.is_file()]
        assert len(files)==1
        digest=hashlib.sha256(files[0].read_bytes()).hexdigest()
    assert digest==manifest['sha256']
    entry={k:entry.get(k) for k in ('ref','date','description','fileName','status','publicScore','privateScore')}
    entry['downloaded_sha256']=digest
    (folder/'kaggle_result.json').write_text(json.dumps(entry,indent=2)+'\n')
    print(entry)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('ref',type=int)
    args=p.parse_args()
    confirm(args.folder,args.ref)
