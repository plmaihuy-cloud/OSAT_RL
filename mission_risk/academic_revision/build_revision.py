from pathlib import Path
import subprocess
P=Path(__file__).resolve().parent
for source,stem in [("manuscript_revised.md","Mission_Risk_Revised"),("Academic_Novelty_Review_VI.md","Academic_Novelty_Review_VI"),("TITLE_PAGE.md","Title_Page_Revised"),("COVER_LETTER.md","Cover_Letter_Revised")]:
    options=["--standalone","-V","geometry:margin=0.85in","-V","mainfont=DejaVu Serif"]
    for ext in (["pdf","tex","docx"] if source=="manuscript_revised.md" else ["pdf"]):
        cmd=["pandoc",source,*options]
        if ext in ["pdf","tex"]: cmd += ["--pdf-engine=xelatex"]
        subprocess.run(cmd+["-o",stem+"."+ext],cwd=P,check=True)
