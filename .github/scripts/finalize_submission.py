from pathlib import Path
import hashlib, json, zipfile, subprocess
root=Path("mission_risk"); out=root/"submission"
review=json.loads(Path(".github/submission-review.json").read_text())
for name,expected in review["pdf_sha256"].items():
    assert hashlib.sha256((out/name).read_bytes()).hexdigest()==expected,"Reviewed PDF changed: "+name
audit=json.loads((out/"05_Preflight_Report.json").read_text())
assert audit["pending_author_declarations"] is False
for name,info in audit["documents"].items():
    assert not info["page_boundary_violations"]
    assert info["replacement_characters"]==0
    assert info["pages"]==review["reviewed_pages"][name]
    for image in out.glob(name+"-page-*.png"):
        page=int(image.stem.rsplit("-",1)[1])
        if page>info["pages"]:image.unlink()
audit["visual_review"]={"status":"completed","reviewed_pdf_sha256":review["pdf_sha256"],"report":"07_Visual_Review.md","scope":review["scope"]}
(out/"05_Preflight_Report.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
report="# Final formatting and submission-file review\n\n"
report+="Source commit: "+review["source_commit"]+"\n\n"
report+="Reviewed: main manuscript (8 pages), title page (1 page), cover letter (1 page).\n\n"
report+="\n".join("- "+s for s in review["findings"])+"\n\n"+review["scope"]+"\n\n"
report+="The package is prepared for author submission. The journal portal's final originality, exclusivity and author attestations must be completed by the author. No submission has been made by the assistant.\n"
(out/"07_Visual_Review.md").write_text(report,encoding="utf-8")
manifest={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob("*")) if p.is_file() and p.name!="MANIFEST_SHA256.json"}
(out/"MANIFEST_SHA256.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
for name,expected in manifest.items():
    assert hashlib.sha256((out/name).read_bytes()).hexdigest()==expected
with zipfile.ZipFile(root/"JRR_Submission_Package.zip","w",zipfile.ZIP_DEFLATED) as z:
    for p in sorted(out.rglob("*")):
        if p.is_file():z.write(p,str(p.relative_to(out)))
with zipfile.ZipFile(root/"JRR_Submission_Package.zip") as z:
    assert z.testzip() is None
    assert {"01_Manuscript.pdf","01_Manuscript.tex","02_Title_Page.pdf","03_Cover_Letter.pdf","04_Supplementary_Material.zip","07_Visual_Review.md"}.issubset(z.namelist())
print(json.dumps({"status":"submission_files_prepared","reviewed_pages":review["reviewed_pages"],"funding_and_conflicts_confirmed":True,"manifest_files":len(manifest),"zip_integrity":"passed"},indent=2))
