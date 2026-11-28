import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, ConfusionMatrixDisplay
from pathlib import Path
out=Path(__file__).parent
rng=np.random.default_rng(42)
n=150
hours=np.round(rng.uniform(1, 8, n),1)
attendance=np.round(rng.uniform(55,100,n),1)
test=np.rint(np.clip(27+5*hours+0.18*attendance+rng.normal(0,10,n),0,100)).astype(int)
final=np.rint(np.clip(8+3*hours+0.25*attendance+0.36*test+rng.normal(0,10,n),0,100)).astype(int)
final[[12,87]]=[5,8]
df=pd.DataFrame({'Student ID':[f'S{i+1:03}' for i in range(n)],'Study hours':hours,'Attendance':attendance,'Test score':test,'Final score':final})
cols=['Study hours','Attendance','Test score','Final score']
print('Dataset shape:',df.shape,'\nMissing values:',df.isna().sum().sum(),'\nDuplicate rows:',df.duplicated().sum())
print(df.head().to_string(index=False))
print('\nDESCRIPTIVE STATISTICS\n'+df[cols].describe().round(2).to_string())
print('\nMEDIAN\n'+df[cols].median().to_string())
corr=df[cols].corr();print('\nCORRELATION\n'+corr.round(3).to_string())
q1,q3=df['Final score'].quantile([.25,.75]);iqr=q3-q1; lo,hi=q1-1.5*iqr,q3+1.5*iqr
flags=df[(df['Final score']<lo)|(df['Final score']>hi)]
print('\nOUTLIERS\nQ1:',q1,'Q3:',q3,'IQR:',iqr,'Fences:',lo,hi)
print(flags.to_string(index=False)); print('Final mean all:',df['Final score'].mean(),'without:',df.loc[~df.index.isin(flags.index),'Final score'].mean())
y=(df['Final score']>=60).astype(int); X=df[cols[:3]]
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
model=make_pipeline(StandardScaler(),LogisticRegression(random_state=42));model.fit(Xtr,ytr);pred=model.predict(Xte)
cm=confusion_matrix(yte,pred,labels=[0,1]);print('\nCLASSIFICATION\nClass counts:',y.value_counts().to_dict(),'Train:',len(ytr),'Test:',len(yte));print('Confusion matrix:\n',cm);print('Accuracy:',accuracy_score(yte,pred),'Precision:',precision_score(yte,pred),'Recall:',recall_score(yte,pred))
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
fig,ax=plt.subplots(figsize=(7.2,3.15));ax.hist(df['Final score'],bins=np.arange(0,111,10),edgecolor='white');ax.set(xlabel='Final score (0–100)',ylabel='Number of students',title='Distribution of final scores',xticks=np.arange(0,101,10));ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/'hist.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(7.2,2.65));ax.boxplot(df['Final score'],vert=False,showmeans=True);ax.set(xlabel='Final score (0–100)',title='Final scores: box plot and outliers',yticks=[],xlim=(0,105));ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(out/'box.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(7.2,3.3));ax.scatter(hours,final,alpha=.65,s=25);m,b=np.polyfit(hours,final,1);xx=np.array([hours.min(),hours.max()]);ax.plot(xx,m*xx+b,color='black',linestyle='--',label='Linear trend');ax.set(xlabel='Study hours per week',ylabel='Final score',title=f'Study hours vs final score (r = {corr.iloc[0,3]:.2f})');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'scatter.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(5.7,4));im=ax.imshow(corr,cmap='coolwarm',vmin=-1,vmax=1);ax.set_xticks(range(4),cols,rotation=25,ha='right');ax.set_yticks(range(4),cols)
for i in range(4):
 for j in range(4): ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',color='white' if abs(corr.iloc[i,j])>.72 else 'black')
fig.colorbar(im,ax=ax,shrink=.8,label='Pearson r');ax.set_title('Correlation matrix');fig.tight_layout();fig.savefig(out/'corr.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(4.5,3.2));ConfusionMatrixDisplay(cm,display_labels=['Fail','Pass']).plot(ax=ax,cmap='Blues',colorbar=False);ax.set_title('Test-set confusion matrix');fig.tight_layout();fig.savefig(out/'cm.png');plt.close(fig)
df.to_csv(out/'students.csv',index=False)
