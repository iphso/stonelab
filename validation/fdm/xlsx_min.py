import zipfile,re,sys
import xml.etree.ElementTree as E
N='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
def sheets(p):
    z=zipfile.ZipFile(p); ss=[]
    if 'xl/sharedStrings.xml' in z.namelist():
        ss=[''.join(t.text or '' for t in si.iter(N+'t')) for si in E.fromstring(z.read('xl/sharedStrings.xml'))]
    names=[s.get('name') for s in E.fromstring(z.read('xl/workbook.xml')).iter(N+'sheet')]
    for i,n in enumerate(names):
        rows=[]
        for r in E.fromstring(z.read(f'xl/worksheets/sheet{i+1}.xml')).iter(N+'row'):
            d={}
            for c in r.iter(N+'c'):
                v=c.find(N+'v')
                if v is None or v.text is None: continue
                d[re.match('[A-Z]+',c.get('r')).group()]=ss[int(v.text)] if c.get('t')=='s' else v.text
            rows.append((int(r.get('r')),d))
        yield n,rows
if __name__=='__main__':
    for n,rows in sheets(sys.argv[1]):
        print('==',n,len(rows),'rows')
        for k,d in rows[:6]: print(k,{c:(v if not re.fullmatch(r'-?[\d.]+([eE][-+]?\d+)?',v) else '#') for c,v in d.items()})
