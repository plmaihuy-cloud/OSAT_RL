from pathlib import Path
import pymupdf,json
from PIL import Image,ImageOps,ImageDraw
P=Path(__file__).resolve().parent
Q=P/"qa";Q.mkdir(exist_ok=True)
audit={}
for stem in ["Mission_Risk_Revised","Academic_Novelty_Review_VI","Title_Page_Revised","Cover_Letter_Revised"]:
 d=pymupdf.open(P/(stem+".pdf"));info=[];thumbs=[]
 for i,p in enumerate(d):
  bad=[]
  for b in p.get_text("dict")["blocks"]:
   for l in b.get("lines",[]):
    for s in l.get("spans",[]):
     x0,y0,x1,y1=s["bbox"]
     if x0<0 or y0<0 or x1>p.rect.width+1 or y1>p.rect.height+1:bad.append(s["text"])
  info.append({"page":i+1,"boundary_violations":bad,"replacement_chars":p.get_text().count("\ufffd")})
  p.get_pixmap(matrix=pymupdf.Matrix(1.2,1.2),alpha=False).save(Q/(stem+"_"+str(i+1)+".png"))
  im=Image.open(Q/(stem+"_"+str(i+1)+".png"));im.thumbnail((306,410));tile=Image.new("RGB",(330,440),"#e5e5e5");tile.paste(im,((330-im.width)//2,12));ImageDraw.Draw(tile).text((12,420),str(i+1),fill="black");thumbs.append(tile)
 sheet=Image.new("RGB",(330*3,440*((len(thumbs)+2)//3)),"#dddddd")
 for i,t in enumerate(thumbs):sheet.paste(t,((i%3)*330,(i//3)*440))
 sheet.save(Q/(stem+"_contact.png"))
 audit[stem]={"pages":len(d),"checks":info}
(P/"results/pdf_audit.json").write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))

