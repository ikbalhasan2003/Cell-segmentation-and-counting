import csv
import html
import math
import re
import textwrap
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

root = Path.cwd()
work = Path(__file__).parent.resolve()
output = root / 'output/pdf'
figures = work / 'figures'
stem = 'Microscopic_Cell_Segmentation_Course_Report'
page_w, page_h = A4
margin = 49
body_w = page_w - 2*margin
top = 779
bottom = 54
ink, muted, teal, pale, edge = ('13283A', '415D6C', '086C65', 'EDF5F5', 'CDDEDF')
fonts = Path('C:/Windows/Fonts')
for name,file in [('Sans','segoeui.ttf'),('Bold','segoeuib.ttf'),('Display','georgia.ttf'),
                  ('Mono','CascadiaMono.ttf'),('Symbols','seguisym.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(fonts/file)))

def col(h):
    return colors.HexColor('#'+h)

image_sizes = {'principle':184,'timeline':76,'microscopy':150,'split':101,'unet':138,
               'training':123,'benchmark':129,'examples':144,'architecture':216,
               'workflow':305,'er':137,'correction_pair':130,'input':194,'draft':181,
               'pen':164,'confirmed':299,'saved':110}
weights = {
    '3':[.30,.70], '4':[.25,.75], '5':[.24,.39,.37], '6':[.26,.74],
    '7':[.27,.34,.39], '8':[.32,.11,.12,.19,.12,.14],
    'bench':[.37,.25,.12,.26], '9':[.22,.39,.39], '10':[.21,.41,.38],
    '11':[.39,.61], '13':[.25,.28,.47], '14':[.36,.64], '16':[.23,.20,.57],
    '17':[.37,.27,.36], '18':[.32,.27,.41], '19':[.19,.25,.13,.11,.12,.10,.10],
    'evidence':[.21,.35,.27,.17], 'rating':[.29,.17,.34,.20],
}

def tab(lines,columns=None):
    return ('table',lines,columns)

def parse():
    pages=[]
    val=list(csv.DictReader((root/'cell_seg/outputs/train_history.csv').open()))
    duration=sum(float(row['time_s']) for row in val)
    content=(work/'report.txt').read_text(encoding='utf-8').replace('{{EPOCH_SECONDS}}',f'{duration:.1f}')
    for line in content.splitlines():
        if not line:
            continue
        if line.startswith('@'):
            number,title=line[1:].split('|',1)
            pages.append(dict(number=number,title=title,blocks=[],toc=number!='+'))
        elif line.startswith('|'):
            row=[c.strip() for c in line.strip('|').split('|')]
            if all(re.fullmatch(r'[:-]+',c) for c in row):
                continue
            blocks=pages[-1]['blocks']
            if blocks and blocks[-1][0]=='table':
                blocks[-1][1].append(row)
            else:
                num=pages[-1]['number']
                if num=='+' and 'benchmarks' in pages[-1]['title']:
                    num='bench'
                widths=weights.get(num)
                blocks.append(tab([row], widths if widths and len(widths)==len(row) else None))
        elif line.startswith('!'):
            file,caption=line[1:].split('|',1)
            pages[-1]['blocks'].append(('image',file,caption))
        elif line.startswith('# '):
            pages[-1]['blocks'].append(('sub',line[2:]))
        elif line.startswith('%'):
            blocks=pages[-1]['blocks']
            if blocks and blocks[-1][0]=='code':
                blocks[-1][1].append(line[1:])
            else:
                blocks.append(('code',[line[1:]]))
        else:
            pages[-1]['blocks'].append(('body',line))
    for page in pages:
        if page['number']=='21':
            page['blocks']=[('columns',*(block[1] for block in page['blocks']))]
    return pages

sources = [
    ('A','Dated project dialogue','project_notes/iterationlog.md'),
    ('B.1','Module prompts','project_notes/module_prompts.md'),
    ('B.2','Compact U-Net integration prompts','compact_unet_session_prompts.md'),
    ('B.3','Touching-nuclei experiment prompts','touching_nuclei_session_prompts.md'),
    ('B.4','Interface upgrade prompts','ui_upgrade_session_prompts.md'),
]

def raw_pages():
    pages=[]
    for number,title,file in sources:
        transcript=(root/file).read_text(encoding='utf-8-sig')
        original=re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]',lambda m:repr(m.group())[1:-1],transcript).splitlines()
        lines=[]
        for line in original:
            if not line:
                lines.append('')
                continue
            lines.extend(textwrap.wrap(line, width=97, replace_whitespace=False, drop_whitespace=False,
                                       subsequent_indent='', break_on_hyphens=False, expand_tabs=False))
        limit=55 if len(title)>23 else 58
        count=math.ceil(len(lines)/limit)
        stride=math.ceil(len(lines)/count)
        for i in range(count):
            part=lines[i*stride:(i+1)*stride]
            blocks=[('body',file),('raw',part)]
            if i==0:
                msg = ('Text of the retained project dialogue log, with print wrapping and one control character shown as its escape. The records give dates and summarized replies and feedback. Original platform transcripts and clock times were unavailable.'
                       if number=='A' else
                       'Verbatim text of the saved prompt file, with line wrapping for print. The file records prompt wording. The project evidence establishes which outcomes were observed.')
                blocks.insert(1,('body',msg))
            pages.append(dict(number=number,title=title if i==0 else title+' · continued',
                              blocks=blocks,toc=i==0,part=f'{i+1} / {count}'))
    return pages

evidence = [
 ['Claim','Source file or record','Version / run','Section'],
 ['Course scope and student plan','Assignment DOCX; supplied IDE brief; phase1_interface.md','Topic 3; 16 steps','1–3'],
 ['30 dialogue rounds','project_notes/iterationlog.md','10–13 Oct 2026','2–3; A'],
 ['DSB 536 / 67 / 67, BBBC003 15','session4_evidence/splits.json; session5_evidence/verified_inputs.csv','Project seed 42; locked external manifest','5, 7–8'],
 ['Deployed checkpoint and settings','cell_seg/config.py; core/compact_unet.py; session3_evidence/run.json','FG96 SHA-256 starts 0ebc9a70655f','6, 11, 15–16'],
 ['Fit history and test loss','cell_seg/outputs/train_history.csv; test_metrics.json; app.log','Eight-epoch CPU ResNet-34 benchmark','7–8'],
 ['FG160 fit and exploratory validation','session4_evidence/training.json; report.md','CPU fine-tune, seed 45','6–7'],
 ['Count MAE and instance F1','session5_evidence/protocol.md; benchmark_summary.csv; benchmark_per_image.csv','Locked FG96 and FG128, 67 + 15 images','6, 8'],
 ['Legacy tuning and ablation','iterationlog.md, Rounds 22–26; cell_seg/ablation.py','ResNet-34 prototype','17–19'],
 ['Student review observations','iterationlog.md, Rounds 6, 11 and 22–25','October development','17'],
 ['Portable launch and repeat Allow','ui_upgrade_evidence/session8/verification.md and browser/replay logs','Regular and portable, 4 Dec 2026','13, 17–19'],
 ['Schema and confirmed output','core/history.py; isolated report walkthrough database','SQLite read-only, 5 Dec 2026','14, 20'],
 ['Screenshots and 44 consistent artifacts','Original browser screenshots and walkthrough verification','Chrome 158, 5 Dec 2026','20'],
]

def assemble():
    cover=dict(number='',title='',blocks=[],toc=False,cover=True)
    rating=dict(number='',title='Grade Rating Form',toc=False,blocks=[
      ('body','School of Computer Science and Engineering, Wuhan Institute of Technology'),
      ('body','Student name ____________________     Student number ____________________'),
      ('body','Class ___________________________     Advisor Huang Qing'),
      tab([['Category','Points','Scoring area','Actual score'],['Report quality','20 / 70','Format, clarity, figures, tables and references',''],
           ['Report quality','30 / 70','Background, design, implementation and technical analysis',''],
           ['Report quality','20 / 70','Summary, findings and conclusions',''],
           ['Design completion','30 / 30','Design, functionality and problem solving',''],
           ['Overall','100','Supervisor Huang Qing','']],weights['rating']),
      ('body','Reviewer comments'),
      ('body','____________________________________________________________________________'),
      ('body','____________________________________________________________________________')])
    contents=dict(number='',title='Contents',blocks=[],toc=False)
    c=dict(number='C',title='Evidence and verification',toc=True,blocks=[
        ('body','This table connects major claims to the archived evidence. Paths are relative to the project root unless stated otherwise.'),
        tab(evidence,weights['evidence']),
        ('sub','Submission and available records'),
        ('body','The source package includes the Python code, requirements, deployed checkpoint and three bundled test images with their masks. The course report contains the project dialogue log and saved prompts. Use Python 3.11 for a fresh environment. The package was exercised with the existing project interpreter. A clean Anaconda install was unavailable for this report-time verification.'),
        ('body','No student name, ID, or class was supplied. The submission form leaves those fields available for completion. The older original ResNet-34 weights, complete agent platform transcripts and deployed checkpoint training curves were unavailable.')])
    pages=[cover,rating,contents,*parse(),*raw_pages(),c]
    toc=[(p['number'],p['title'],str(i)) for i,p in enumerate(pages,1) if p['toc']]
    contents['blocks']=[tab([['§','Section','Page'],*toc],[.12,.76,.12]),('caption','Appendix B preserves the saved prompt files. Appendix C identifies the evidence behind the principal implementation and result claims.')]
    return pages

style_data={
    'body':('Sans',10.25,14.4,ink,7.3),
    'sub':('Bold',12,16,teal,6),
    'caption':('Sans',9,12.2,muted,9),
    'table':('Sans',9.15,12.2,ink,0),
    'thead':('Bold',9.15,12.2,'FFFFFF',0),
    'contents':('Sans',10,12.5,ink,0),
    'code':('Mono',8.05,10.7,ink,0),
    'raw':('Mono',8.25,10.2,ink,0),
    'title':('Display',27,31,ink,9),
}
styles={k:ParagraphStyle(k,fontName=f,fontSize=s,leading=l,textColor=col(c),
                         splitLongWords=True,spaceAfter=n)
        for k,(f,s,l,c,n) in style_data.items()}

def markup(msg):
    msg=re.sub(r'`([^`]+)`',r'\1',msg)
    parts=re.split(r'(https://[^\s]+)',msg)
    for i,part in enumerate(parts):
        x=html.escape(part)
        parts[i]=f'<link href="{x}" color="#{teal}">{x}</link>' if i%2 else x
    return ''.join(parts)

def img_dimensions(key):
    path=figures/(key+'.png')
    with Image.open(path) as im:
        ratio=im.width/im.height
    height=min(image_sizes[key],body_w/ratio)
    return path,height*ratio,height

def draw_pdf(pages):
    target=output/(stem+'.pdf')
    pdf=canvas.Canvas(str(target),pagesize=A4,pageCompression=1)
    pdf.setTitle('Microscopic Cell Image Adhesion Segmentation and Automatic Counting System')
    pdf.setSubject('Introduction to Artificial Intelligence final course report')
    overflow=[]
    def para(value,kind,x,y,width=body_w):
        p=Paragraph(markup(value),styles[kind])
        _,h=p.wrap(width,1000)
        p.drawOn(pdf,x,y-h)
        return y-h-style_data[kind][-1]
    for i,p in enumerate(pages,1):
        if p.get('cover'):
            pdf.setFillColor(col(pale))
            pdf.rect(0,0,page_w,280,fill=1,stroke=0)
            pdf.setStrokeColor(col(teal))
            pdf.setLineWidth(4)
            pdf.line(margin,739,margin+62,739)
            y=para('WUHAN INSTITUTE OF TECHNOLOGY', 'sub', margin,726)
            y=para('School of Computer Science and Engineering', 'body',margin,y)
            y-=43
            for line in ['Microscopic Cell Image','Adhesion Segmentation and','Automatic Counting System']:
                y=para(line,'title',margin,y)
            y=para('Introduction to Artificial Intelligence · Final Project · Topic 3','sub',margin,y-14)
            path,w,h=img_dimensions('principle')
            pdf.drawImage(str(path),margin+(body_w-w)/2,305,width=w,height=h,mask='auto')
            y=226
            for line in ['Student name _____________________________________','Student ID ________________________________________','Major class ________________________________________','Advisor  Huang Qing','Score ____________________________________________']:
                y=para(line,'body',margin,y)-5
        else:
            pdf.setFont('Bold',8)
            pdf.setFillColor(col(teal))
            pdf.drawString(margin,806,'INTRODUCTION TO ARTIFICIAL INTELLIGENCE')
            pdf.setFont('Sans',8)
            pdf.setFillColor(col(muted))
            pdf.drawRightString(page_w-margin,806,'TOPIC 3   /   COURSE REPORT')
            pdf.setStrokeColor(col(edge))
            pdf.line(margin,796,page_w-margin,796)
            label=p['number'] if p['number']!='+' else 'CONTINUED'
            y=top
            if label:
                y=para(('SECTION '+label if label.isdecimal() else 'APPENDIX '+label if label!='CONTINUED' else label) +
                       (('   /   '+p['part']) if p.get('part') else ''),'caption',margin,y)
            y=para(p['title'],'title',margin,y)
            pdf.bookmarkPage('page'+str(i))
            if p['toc'] or p['title']=='Contents':
                pdf.addOutlineEntry((p['number']+'  ' if p['number'] else '')+p['title'],'page'+str(i),level=0)
            for block in p['blocks']:
                kind,*args=block
                if kind in ('body','sub','caption'):
                    y=para(args[0],kind,margin,y)
                elif kind=='columns':
                    gap=24
                    width=(body_w-gap)/2
                    y=min(para(value,'body',margin+j*(width+gap),y,width) for j,value in enumerate(args))
                elif kind=='table':
                    rows,widths=args
                    is_contents=p['title']=='Contents'
                    widths=widths or [1/len(rows[0])]*len(rows[0])
                    prepared=[[Paragraph(markup(c),styles['thead' if j==0 else 'contents' if is_contents else 'table'])
                               for c in row] for j,row in enumerate(rows)]
                    t=Table(prepared,colWidths=[body_w*v for v in widths])
                    t.setStyle(TableStyle([
                        ('VALIGN',(0,0),(-1,-1),'TOP'),
                        ('BACKGROUND',(0,0),(-1,0),col(teal)),
                        ('ROWBACKGROUNDS',(0,1),(-1,-1),[col('FFFFFF'),col(pale)]),
                        ('TOPPADDING',(0,0),(-1,-1),3.7),('BOTTOMPADDING',(0,0),(-1,-1),4.0),
                        ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
                        ('LINEBELOW',(0,0),(-1,-1),.3,col(edge))]))
                    _,h=t.wrap(body_w,1000)
                    t.drawOn(pdf,margin,y-h)
                    if is_contents:
                        yy=y-t._rowHeights[0]
                        for row,height in zip(rows[1:],t._rowHeights[1:]):
                            pdf.linkRect('', 'page'+row[-1], (margin,yy-height,page_w-margin,yy),relative=0,thickness=0)
                            yy-=height
                    y-=h+10
                elif kind=='image':
                    key,caption=args
                    path,w,h=img_dimensions(key)
                    pdf.drawImage(str(path),margin+(body_w-w)/2,y-h,width=w,height=h,mask='auto')
                    y=para(caption,'caption',margin,y-h-5)
                elif kind in ('raw','code'):
                    f,size,lead,_,_=style_data[kind]
                    raw=args[0]
                    if kind=='code':
                        pdf.setFillColor(col(pale))
                        pdf.rect(margin,y-(len(raw)*lead+12),body_w,len(raw)*lead+12,fill=1,stroke=0)
                        y-=6
                    obj=pdf.beginText(margin+(7 if kind=='code' else 0),y-size)
                    obj.setFont(f,size)
                    obj.setFillColor(col(ink))
                    obj.setLeading(lead)
                    for line in raw:
                        assert pdfmetrics.stringWidth(line,f,size)<body_w+1,('long raw',line)
                        if '❌' in line:
                            left,right=line.split('❌',1)
                            obj.textOut(left)
                            obj.setFont('Symbols',size)
                            obj.textOut('❌')
                            obj.setFont(f,size)
                            obj.textLine(right)
                        else:
                            obj.textLine(line)
                    pdf.drawText(obj)
                    y-=len(raw)*lead+(12 if kind=='code' else 0)
            print(f'{i:02} {y:6.1f} {p["title"]}')
            if y<bottom:
                overflow.append((i,round(y,1),p['title']))
            pdf.setStrokeColor(col(edge))
            pdf.line(margin,43,page_w-margin,43)
            pdf.setFont('Sans',8)
            pdf.setFillColor(col(muted))
            pdf.drawString(margin,28,'MICROSCOPIC CELL SEGMENTATION & COUNTING')
            pdf.setFont('Bold',9)
            pdf.drawRightString(page_w-margin,28,f'{i:02}')
        pdf.showPage()
    if overflow:
        raise ValueError(f'Pages cross the safe bottom margin: {overflow}')
    pdf.save()

def xml(tag,**attributes):
    el=OxmlElement('w:'+tag)
    for k,v in attributes.items():
        el.set(qn('w:'+k),str(v))
    return el

def set_cell(cell,background=None):
    tcPr=cell._tc.get_or_add_tcPr()
    if background:
        tcPr.append(xml('shd',fill=background))
    margins=xml('tcMar')
    for key,width in [('top',64),('bottom',63),('start',140),('end',140)]:
        margins.append(xml(key,w=width,type='dxa'))
    tcPr.append(margins)
    cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.TOP

def word(pages):
    doc=Document()
    sec=doc.sections[0]
    sec.page_width,sec.page_height=Pt(page_w),Pt(page_h)
    sec.left_margin=sec.right_margin=Pt(margin)
    sec.top_margin=Pt(58)
    sec.bottom_margin=Pt(47)
    sec.header_distance=Pt(24)
    sec.footer_distance=Pt(25)
    sec.different_first_page_header_footer=True
    props=doc.core_properties
    props.title='Microscopic Cell Image Adhesion Segmentation and Automatic Counting System'
    props.subject='Introduction to Artificial Intelligence final project'
    base=doc.styles['Normal']
    base.font.name='Segoe UI'
    base.font.size=Pt(10.25)
    base.paragraph_format.space_after=Pt(0)
    base.paragraph_format.widow_control=False
    word_fonts={'Sans':'Segoe UI','Bold':'Segoe UI','Display':'Georgia','Mono':'Cascadia Mono'}
    for kind,(f,size,lead,color,space) in style_data.items():
        s=doc.styles.add_style('Report '+kind,WD_STYLE_TYPE.PARAGRAPH)
        s.base_style=base
        s.font.name=word_fonts[f]
        s.font.size=Pt(size)
        s.font.color.rgb=RGBColor.from_string(color)
        s.font.bold=f=='Bold'
        s.paragraph_format.line_spacing=Pt(lead)
        s.paragraph_format.space_after=Pt(space)
        s.paragraph_format.keep_together=False
        s.paragraph_format.keep_with_next=False
        if kind in ('title','sub'):
            s.element.get_or_add_pPr().append(xml('outlineLvl',val=(0 if kind=='title' else 1)))
    def branded(section, label, suffix, field=False):
        p=section.paragraphs[0]
        p.style='Report caption'
        p.paragraph_format.tab_stops.add_tab_stop(Pt(body_w), WD_TAB_ALIGNMENT.RIGHT)
        p.add_run(label+'\t'+suffix)
        if field:
            p._p.append(xml('fldSimple',instr='PAGE'))
    branded(sec.header,'INTRODUCTION TO ARTIFICIAL INTELLIGENCE','TOPIC 3   /   COURSE REPORT')
    branded(sec.footer,'MICROSCOPIC CELL SEGMENTATION & COUNTING','',True)
    def linked(p,msg):
        msg=re.sub(r'`([^`]+)`',r'\1',msg)
        for i,part in enumerate(re.split(r'(https://[^\s]+)',msg)):
            if i%2:
                rel=p.part.relate_to(part,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True)
                link=xml('hyperlink')
                link.set(qn('r:id'),rel)
                run=xml('r')
                prop=xml('rPr')
                prop.append(xml('color',val=teal))
                run.append(prop)
                t=xml('t')
                t.text=part
                run.append(t)
                link.append(run)
                p._p.append(link)
            elif part:
                p.add_run(part)
        return p
    def xp(msg='',kind='body',before=0,after=None,paragraph=None):
        p=doc.add_paragraph(style='Report '+kind) if paragraph is None else paragraph
        p.style='Report '+kind
        if before:
            p.paragraph_format.space_before=Pt(before)
        if after is not None:
            p.paragraph_format.space_after=Pt(after)
        return linked(p,msg)
    def word_img(key):
        path,w,h=img_dimensions(key)
        p=xp('',after=4)
        p.paragraph_format.line_spacing=Pt(h+3)
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path),Pt(w),Pt(h))
    for i,page in enumerate(pages,1):
        if i>1:
            start=doc.add_paragraph(style='Report caption')
            start.paragraph_format.page_break_before=True
        else:
            start=None
        if page.get('cover'):
            xp('WUHAN INSTITUTE OF TECHNOLOGY','sub',before=52)
            xp('School of Computer Science and Engineering')
            for j,line in enumerate(['Microscopic Cell Image','Adhesion Segmentation and','Automatic Counting System']):
                xp(line,'title',before=(39 if j==0 else 0),after=2)
            xp('Introduction to Artificial Intelligence · Final Project · Topic 3','sub',before=12,after=22)
            word_img('principle')
            for j,line in enumerate(['Student name _____________________________________','Student ID ________________________________________','Major class ________________________________________','Advisor  Huang Qing','Score ____________________________________________']):
                xp(line,before=(36 if j==0 else 0),after=11)
            continue
        number=page['number']
        label='SECTION '+number if number.isdecimal() else 'CONTINUED' if number=='+' else 'APPENDIX '+number if number else ''
        if page.get('part'):
            label+='   /   '+page['part']
        if label:
            xp(label,'caption',paragraph=start)
            xp(page['title'],'title')
        else:
            xp(page['title'],'title',paragraph=start)
        for kind,*args in page['blocks']:
            if kind in ('body','caption','sub'):
                xp(args[0],kind)
            elif kind=='columns':
                tb=doc.add_table(rows=1,cols=2)
                tb.autofit=False
                for column,cell,value in zip(tb.columns,tb.rows[0].cells,args):
                    column.width=cell.width=Pt(body_w/2)
                    set_cell(cell)
                    xp(value,paragraph=cell.paragraphs[0])
            elif kind=='image':
                key,caption=args
                word_img(key)
                xp(caption,'caption')
            elif kind=='table':
                rows,widths=args
                widths=widths or [1/len(rows[0])]*len(rows[0])
                tb=doc.add_table(rows=0,cols=len(widths))
                tb.autofit=False
                for column,w in zip(tb.columns,widths):
                    column.width=Pt(body_w*w)
                for ix,row in enumerate(rows):
                    tr=tb.add_row()
                    tr._tr.get_or_add_trPr().append(xml('cantSplit'))
                    for cell,w,c in zip(tr.cells,widths,row):
                        cell.width=Pt(body_w*w)
                        set_cell(cell,teal if ix==0 else pale if ix%2==0 else None)
                        xp(c,'thead' if ix==0 else 'contents' if page['title']=='Contents' else 'table',
                           paragraph=cell.paragraphs[0])
                p=xp('',after=4)
                p.paragraph_format.line_spacing=Pt(3)
            elif kind in ('raw','code'):
                lines=args[0]
                p=doc.add_paragraph(style='Report '+kind)
                p.add_run('\n'.join(lines))
                if kind=='code':
                    p.paragraph_format.space_after=Pt(9)
                    p._p.get_or_add_pPr().append(xml('shd',fill=pale))
    doc.save(output/(stem+'.docx'))

pages=assemble()
draw_pdf(pages)
word(pages)
