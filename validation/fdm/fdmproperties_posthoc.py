import sys,json,zipfile,csv,io,math,itertools
z=zipfile.ZipFile(sys.argv[1]);pred={r['id']:r for r in json.load(open(sys.argv[2]))}
lab={'A':'A','D':'D','G':'G','45N':'N45','60N':'N60','90N':'N90'};dim={}
for t,n in((1,27),(2,21)):
  for k in range(1,n+1):
    R={r[0]:r[1] for r in csv.reader(io.StringIO(z.read(f'Data/TensileTest{t}/Specimen_RawData_{k}.csv').decode('latin1'))) if len(r)>1}
    s=lab.get(R['Specimen label'].replace('ID. ','')[:-1])
    if s: dim.setdefault(s,[]).append((float(R['Width']),float(R['Thickness'])))
E={'A':(1808.3,71.7,3),'D':(1482.6,59.6,3),'G':(655.9,71.8,3),'N45':(1665.8,161.2,3),'N60':(1604.3,36.7,3),'N90':(1483.7,74.4,5)}
def offax(r,th,nu=.35):
  G=1/(2*(1+nu));a,b=1-r,1-math.sqrt(r);E1,E2,G12=a,b,2*G*a*b/(a+b);n=a*nu;c,s=math.cos(th),math.sin(th)
  return 1/(c**4/E1+s**4/E2+(1/G12-2*n/E1)*s*s*c*c)
ang=dict(A=0,D=10,G=90,N45=45,N60=60,N90=90);P={}
for s,d in dim.items():
  w=sum(x for x,_ in d)/len(d);t=sum(y for _,y in d)/len(d);p=pred[s]
  env=p['width_mm']+(.4 if s in'ADG' else .36) if s!='A' else 25.2+.4
  rv=1-(1-p['rho'])*env*p['thickness_mm']/(w*t)   # volume conserved, measured envelope
  rm=.2198 if s in'ADG' else .0909
  P[s]=(offax(rv,math.radians(ang[s])) if rv>0 else 1,offax(rm,math.radians(ang[s])))
  print(s,f'measured w {w:.2f} t {t:.3f} | commanded w {env:.2f} t {p["thickness_mm"]:.2f} | void: commanded {p["rho"]:.3f} from measured envelope {rv:.3f} microscopy {rm}')
for i,nm in((0,'closed, measured envelope'),(1,'closed, microscopy voids')):
  c=E['A'][0]/P['A'][i];print(nm,{s:f'{100*(c*P[s][i]/E[s][0]-1):+.0f}%' for s in P if s!='A'})
for a,b in itertools.combinations(E,2):
  d=E[a][0]-E[b][0]
  if abs(d)>2*math.sqrt(E[a][1]**2/E[a][2]+E[b][1]**2/E[b][2]):
    q=lambda m:'ok ' if (pred[a][m]-pred[b][m])*d>0 else 'BAD'
    print(a,b,'pipeline',q('pipeline'),'massOnly',q('massOnly'),'microscopy','ok' if (P[a][1]-P[b][1])*d>0 else 'BAD')
