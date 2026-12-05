import re
import zipfile
from pathlib import Path

from docx import Document
from PIL import Image, ImageDraw, ImageFont
import pypdfium2 as pdfium

root=Path.cwd()
output=root/'output/pdf'
work=Path(__file__).parent.resolve()
render=work/'render'
render.mkdir(exist_ok=True)
stem='Microscopic_Cell_Segmentation_Course_Report'
pdf=pdfium.PdfDocument(output/(stem+'.pdf'))
doc=Document(output/(stem+'.docx'))
texts=[]
figure_pages=[]
for i,page in enumerate(pdf,1):
    p=page.get_textpage()
    value=p.get_text_range()
    assert '�' not in value, (i,'replacement glyph')
    texts.append(value)
    if 'Figure ' in value and i<30:
        figure_pages.append(i)
    scale=1.28 if i<=29 or i==len(pdf) else .58
    bitmap=page.render(scale=scale)
    bitmap.to_pil().convert('RGB').save(render/f'{i:02}.png')
    bitmap.close()

toc=texts[2]
titles=[p.text for p in doc.paragraphs if p.style.name=='Report title']
figures=[p.text for p in doc.paragraphs if p.style.name=='Report caption' and re.match(r'Figure \d+\.',p.text)]
assert len(titles)==len(pdf)+2
assert len(figures)==17
assert len(doc.inline_shapes)==18
assert len(doc.tables)>15
for i,caption in enumerate(figures,1):
    assert re.search(fr'Figure {i}\.', '\n'.join(texts))
for i,title in enumerate(titles[3:],2):
    extracted=re.sub(r'\s+',' ',texts[i-1])
    assert title in extracted,(i,title,extracted[:200])
for i in range(1,31):
    assert re.search(fr'### Round {i} ', '\n'.join(texts))
with zipfile.ZipFile(output/(stem+'.docx')) as archive:
    assert archive.testzip() is None
    xml=archive.read('word/document.xml').decode()
    assert xml.count('w:pageBreakBefore')==len(pdf)-1
    assert 'Pen' in xml and '0.654' in xml
for group in range((len(pdf)+11)//12):
    sheet=Image.new('RGB',(1400,1520),'#e9edf0')
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf',16)
    for j in range(12):
        i=group*12+j+1
        if i>len(pdf):
            continue
        img=Image.open(render/f'{i:02}.png')
        img.thumbnail((326,465))
        x,y=(j%4)*350+12,(j//4)*505+8
        sheet.paste(img,(x,y))
        draw.text((x,y+470),f'Page {i:02}',font=font,fill='#13283a')
    sheet.save(render/f'contact-{group+1}.jpg',quality=90)
print(f'{len(pdf)} PDF pages, 22 numbered chapters, {len(figures)} captions, 30 dialogue rounds')
print('Pages with numbered figures:',figure_pages)
