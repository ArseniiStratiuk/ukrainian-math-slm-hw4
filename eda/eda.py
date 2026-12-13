import pandas as pd, re, json, collections
D='/workspace/hw4/data/'
tr=pd.read_csv(D+'train.csv',dtype=str,keep_default_na=False)
te=pd.read_csv(D+'test.csv',dtype=str,keep_default_na=False)
ss=pd.read_csv(D+'sample_submission.csv',dtype=str,keep_default_na=False)
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',120)
print('== shapes'); print('train',tr.shape,'test',te.shape,'sample_sub',ss.shape)
print('== columns'); print('train',list(tr.columns)); print('test',list(te.columns)); print('sample_sub',list(ss.columns))
tr2=pd.read_csv(D+'train.csv'); te2=pd.read_csv(D+'test.csv'); ss2=pd.read_csv(D+'sample_submission.csv')
print('== pandas default dtypes'); print(tr2.dtypes.to_string()); print(te2.dtypes.to_string()); print(ss2.dtypes.to_string())
print('== nulls (default read)'); print(tr2.isna().sum().to_string()); print(te2.isna().sum().to_string())
print('== id checks')
print('train ids unique',tr.id.is_unique,'test ids unique',te.id.is_unique,'sample ids unique',ss.id.is_unique)
print('id len distribution train',tr.id.str.len().value_counts().to_dict(),'test',te.id.str.len().value_counts().to_dict())
print('sample ids == test ids (same order)',list(ss.id)==list(te.id),'same set',set(ss.id)==set(te.id))
print('train/test id overlap',len(set(tr.id)&set(te.id)))
print('sample_submission answer values',ss.answer.value_counts().to_dict())
print('== skills'); 
sk=tr.groupby('skill').size().rename('train').to_frame().join(te.groupby('skill').size().rename('test'),how='outer').fillna(0).astype(int)
print(sk.sort_values('train',ascending=False).to_string()); print('n skills train',tr.skill.nunique(),'test',te.skill.nunique(),'only in test',sorted(set(te.skill)-set(tr.skill)),'only in train',sorted(set(tr.skill)-set(te.skill)))
print('skill->title 1:1 in train',tr.groupby('skill').skill_title.nunique().max()==1)
print('== answer format')
def kind(a):
    a=a.strip()
    if re.fullmatch(r'-?\d+',a): return 'integer'
    if re.fullmatch(r'-?\d+[.,]\d+',a): return 'decimal(,)' if ',' in a else 'decimal(.)'
    if re.fullmatch(r'-?\d+/\d+',a): return 'fraction a/b'
    if re.fullmatch(r'-?\d+\s+\d+/\d+',a): return 'mixed number'
    if re.fullmatch(r'-?[\d\s.,]+',a): return 'numeric-other'
    return 'text'
tr['akind']=tr.answer.map(kind); print(tr.akind.value_counts().to_string())
for k in tr.akind.unique():
    print('--',k); print(tr[tr.akind==k].answer.sample(min(8,(tr.akind==k).sum()),random_state=0).tolist())
print('answers with leading/trailing whitespace',(tr.answer!=tr.answer.str.strip()).sum())
print('answers with spaces inside',tr.answer.str.contains(' ').sum(), tr[tr.answer.str.contains(' ')].answer.head(8).tolist())
print('answers with comma',tr.answer.str.contains(',').sum(),'with dot',tr.answer.str.contains(r'\.').sum(),'with slash',tr.answer.str.contains('/').sum(),'negative',tr.answer.str.startswith('-').sum())
print('answers with letters',tr.answer.str.contains(r'[A-Za-zА-Яа-яІіЇїЄєҐґ]').sum()); print(tr[tr.answer.str.contains(r'[A-Za-zА-Яа-яІіЇїЄєҐґ]')].answer.value_counts().head(20).to_dict())
ints=tr[tr.akind=='integer'].answer.astype(float); print('integer answers describe'); print(ints.describe().to_string()); print('digits count dist',tr[tr.akind=='integer'].answer.str.len().value_counts().sort_index().to_dict())
print('most common answers',tr.answer.value_counts().head(15).to_dict())
print('== answer type by skill (non-integer share)'); g=tr.groupby('skill').akind.apply(lambda s:(s!='integer').mean()); print(g[g>0].sort_values(ascending=False).to_string())
print('== text lengths (chars / words)')
for n,d in [('train',tr),('test',te)]:
    L=d.statement.str.len(); W=d.statement.str.split().str.len(); print(n,'chars',L.describe().round(1).to_dict(),'words max',W.max(),'median',W.median())
print('== statement properties')
cyr=lambda s:len(re.findall(r'[А-Яа-яІіЇїЄєҐґ]',s)); lat=lambda s:len(re.findall(r'[A-Za-z]',s))
for n,d in [('train',tr),('test',te)]:
    print(n,'has cyrillic',(d.statement.map(cyr)>0).mean().round(4),'has latin letters',(d.statement.map(lat)>0).mean().round(4),'multi-line',d.statement.str.contains('\n').mean().round(4))
print('pure-expression ("Обчисли:") share train',tr.statement.str.startswith('Обчисли').mean().round(3),'test',te.statement.str.startswith('Обчисли').mean().round(3))
print('== other train columns')
for c in ['steps','hints','typical_errors']:
    print(c,'empty "[]" share',(tr[c]=='[]').mean().round(3),'example non-empty:',tr[tr[c]!='[]'][c].iloc[0][:300] if (tr[c]!='[]').any() else None)
print('== steps example'); print(tr[tr.steps!='[]'].iloc[0][['statement','answer','steps']].to_dict())
print('== duplicates / overlap')
norm=lambda s:re.sub(r'\s+',' ',s.strip().lower())
tr['n']=tr.statement.map(norm); te['n']=te.statement.map(norm)
print('train duplicate statements',tr.n.duplicated().sum(),'; distinct statements with conflicting answers',(tr.groupby('n').answer.nunique()>1).sum())
print('test duplicate statements',te.n.duplicated().sum())
ov=set(tr.n)&set(te.n); print('exact (normalised) statement overlap train/test: unique statements',len(ov),'test rows affected',te.n.isin(ov).sum(),'/',len(te))
mp=tr.groupby('n').answer.agg(lambda s:s.value_counts().index[0])
m=te[te.n.isin(ov)].copy(); print('overlap rows by skill',m.skill.value_counts().head(10).to_dict())
digits=lambda s:re.sub(r'\d+','#',s)
tr['t']=tr.n.map(digits); te['t']=te.n.map(digits)
tov=set(tr.t)&set(te.t); print('template overlap (numbers masked): unique templates in test',te.t.nunique(),'of which in train',len(set(te.t)&set(tr.t)),'; test rows with a train template',te.t.isin(tr.t).sum(),'/',len(te))
print('train templates',tr.t.nunique())
print('== samples train'); print(tr[['id','skill','statement','answer']].sample(5,random_state=1).to_string())
print('== samples test'); print(te[['id','skill','statement']].sample(5,random_state=1).to_string())
print('== longest train statements'); print(tr.assign(L=tr.statement.str.len()).nlargest(3,'L')[['skill','statement','answer']].to_string())
print('== one example per skill (train)')
for s,g in tr.groupby('skill'):
    r=g.iloc[0]; print(f'{s:12s} | {r.statement} => {r.answer}')
print('== non-integer answer examples by skill')
for s in ['D-SUB','D-ADD','D-MUL10','F-MIXED','F-REDUCE']:
    g=tr[tr.skill==s]; print(s,list(zip(g.statement.head(4),g.answer.head(4))))
dec=tr[tr.akind=='decimal(.)'].answer.str.split('.').str[1]
print('decimal places dist',dec.str.len().value_counts().sort_index().to_dict(),'ends with 0:',dec.str.endswith('0').sum())
print('decimal separator in statements: comma-decimal statements',tr.statement.str.contains(r'\d,\d').sum(),'dot-decimal statements',tr.statement.str.contains(r'\d\.\d').sum())
print('fractions: reduced? ',sum(__import__('math').gcd(int(a.split('/')[0]),int(a.split('/')[1]))==1 for a in tr[tr.akind=='fraction a/b'].answer),'/',(tr.akind=='fraction a/b').sum(),' improper (num>=den):',sum(int(a.split('/')[0])>=int(a.split('/')[1]) for a in tr[tr.akind=='fraction a/b'].answer))
print('F-MIXED answers sample',tr[tr.skill=='F-MIXED'][['statement','answer']].head(8).to_string())
print('== format quirk: integer divided by 10/100/1000 -> fraction answer')
pat=r'^Обчисли: \d+ : 10+$'
m=tr.statement.str.match(pat); print('train rows matching',m.sum(),'answers:',tr[m].answer.tolist())
print('test rows matching (inputs only)',te.statement.str.match(pat).sum())
print('D-MUL10 train answer kinds',tr[tr.skill=='D-MUL10'].akind.value_counts().to_dict())
