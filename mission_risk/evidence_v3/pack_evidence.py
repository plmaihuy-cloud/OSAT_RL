from pathlib import Path
import argparse,hashlib,json,zipfile
P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--baseline',type=Path,default=P.parent/'academic_revision');args=ap.parse_args()
files={}
names=['run_evidence.py','audit_evidence.py','build_evidence.py','qa_pdfs.py','pack_evidence.py','requirements.txt','README.md','manuscript_evidence.md','Mission_Risk_Evidence_Manuscript.pdf','Mission_Risk_Evidence_Manuscript.tex','Mission_Risk_Evidence_Manuscript.docx','Evidence_Review_VI.md','Evidence_Review_VI.pdf','TITLE_PAGE.md','COVER_LETTER.md']
for name in names:files['evidence_v3/'+name]=P/name
for folder in ['execution','figures']:
    for f in sorted((P/folder).rglob('*')):
        if f.is_file():files['evidence_v3/'+str(f.relative_to(P))]=f
base_names=['manuscript_revised.md','TITLE_PAGE.md','COVER_LETTER.md','study.cjs','verify_reference.cjs','extend_analysis.py','results/alias_family_grid.csv','results/design_bounds.csv','results/exact_interval_sensitivity.csv','results/extension_summary.json']
for name in base_names:files['academic_revision/'+name]=args.baseline/name
for folder in ['figures','reference']:
    for f in sorted((args.baseline/folder).glob('*')):
        if f.is_file():files['academic_revision/'+folder+'/'+f.name]=f
manifest={name:hashlib.sha256(f.read_bytes()).hexdigest() for name,f in files.items()}
zpath=P/'Mission_Risk_Expanded_Data.zip'
with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
    for name,f in files.items():z.write(f,arcname=name)
    z.writestr('MANIFEST_SHA256.json',json.dumps(manifest,indent=2))
with zipfile.ZipFile(zpath) as z:
    assert z.testzip() is None
    for name,digest in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
metadata=dict(members=len(files)+1,bytes=zpath.stat().st_size,sha256=hashlib.sha256(zpath.read_bytes()).hexdigest(),all_crc_and_member_hashes_passed=True)
(P/'EVIDENCE_ARCHIVE_META.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata,indent=2))
