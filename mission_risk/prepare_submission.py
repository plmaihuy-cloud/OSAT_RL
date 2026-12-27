from pathlib import Path
import subprocess, json, shutil, zipfile, hashlib, re, os
import pymupdf
out=Path("submission")
out.mkdir(exist_ok=True)
def build(src,name):
    for ext in ("tex","pdf","docx"):
        cmd=["pandoc",str(src),"--standalone","-o",str(out/(name+"."+ext))]
        if ext in ("pdf","tex"):cmd+=["-V","geometry:margin=1in","-V","mainfont=DejaVu Serif"]
        if ext=="pdf":cmd+=["--pdf-engine=xelatex"]
        subprocess.run(cmd,check=True)
build("manuscript.md","01_Manuscript")
build("TITLE_PAGE.md","02_Title_Page")
build("COVER_LETTER.md","03_Cover_Letter")
with zipfile.ZipFile(out/"04_Supplementary_Material.zip","w",zipfile.ZIP_DEFLATED) as z:
    for name in ["study.cjs","verify_reference.cjs"]:
        z.write(name)
    z.writestr("README.md", """# Reproducibility supplement
All observations are synthetic binomial-count simulations. No controller or EtherCAT measurements are used.
Run node study.cjs followed by node verify_reference.cjs from the extracted folder.
The source defines 45 configurations, seven policies and 1,000 replications per configuration, plus three reset-misspecification stress configurations.
The supplied reference contains 315 summary rows and three stress summaries. A successful rerun matches these values within absolute tolerance 1e-9.
The Monte Carlo records across policies share random numbers and must not be treated as independent policy samples.
Confidence guarantees assume the declared class catalog and fresh independent audit batches. They do not cover omitted reset mechanisms.
The numerical study does not establish superiority of adaptive audit selection or reliability of physical equipment.
""")
    for folder in ["reference","results"]:
        for p in Path(folder).rglob("*"):
            if p.is_file():z.write(p)
audit={"documents":{},"pending_author_declarations":"[Author confirmation required" in Path("manuscript.md").read_text(),"visual_review":"Rendered pages available for inspection; see 07_Visual_Review.md","source_commit":os.environ.get("GITHUB_SHA")}
for name in ["01_Manuscript","02_Title_Page","03_Cover_Letter"]:
    doc=pymupdf.open(out/(name+".pdf"));full="";violations=[]
    for i,page in enumerate(doc):
        text=page.get_text();full+=text
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines",[]):
                for span in line.get("spans",[]):
                    x0,y0,x1,y1=span["bbox"]
                    if x0<0 or y0<0 or x1>page.rect.width+1 or y1>page.rect.height+1:
                        violations.append({"page":i+1,"text":span["text"],"bbox":span["bbox"]})
        page.get_pixmap(matrix=pymupdf.Matrix(1,1),alpha=False).save(out/(name+"-page-"+str(i+1)+".png"))
    assert not violations,(name,violations)
    assert len(full)>100,(name,"empty PDF")
    assert not doc.metadata.get("author"),(name,"unexpected PDF author metadata")
    if name=="01_Manuscript":
        for ident in ["plmaihuy@gmail.com","0009-0001-2812-2689","Mai Ngoc Huy"]:
            assert ident not in full,"Anonymization failure: "+ident
    (out/(name+".txt")).write_text(full,encoding="utf-8")
    audit["documents"][name]={"pages":len(doc),"characters":len(full),"page_boundary_violations":violations,"replacement_characters":full.count("\ufffd")}
(out/"05_Preflight_Report.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
(out/"06_Upload_Instructions.md").write_text("""# Journal of Risk and Reliability submission
1. Main document: 01_Manuscript.tex and its required sources, or 01_Manuscript.docx. Use 01_Manuscript.pdf for review.
2. Title page: 02_Title_Page.pdf or .docx, editor-only.
3. Cover letter: 03_Cover_Letter.pdf or .docx.
4. Supplement: 04_Supplementary_Material.zip.
5. Inspect PNG page renders and the preflight report before upload.
6. Funding and competing-interest declarations were explicitly confirmed by the author for this study.
7. The human author must make the journal's originality/exclusivity declarations at submission.
No manuscript has been submitted by this workflow. A successful technical build is not a finding of novelty or a guarantee of acceptance.
""",encoding="utf-8")
manifest={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob("*") if p.is_file()}
(out/"MANIFEST_SHA256.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
with zipfile.ZipFile("JRR_Submission_Package.zip","w",zipfile.ZIP_DEFLATED) as z:
    for p in out.rglob("*"):
        if p.is_file():z.write(p,str(p.relative_to(out)))
print(json.dumps(audit,indent=2))
