import csv,matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.style':'normal','pdf.fonttype':42})
a={(x['Method'],x['Task']):x for x in csv.DictReader(open('Comparison.csv'))}
for r in csv.DictReader(open('verification/summary.csv')):
 if r['Method']!='Qwen32 verifier':continue
 t='Concept' if r['Task']=='Name' else 'Category'
 n=int(r['N']);h=int(r['Correct or covered']);p=h/n;z=1.96
 m=(p+z*z/(2*n))/(1+z*z/n);w=z*(p*(1-p)/n+z*z/(4*n*n))**.5/(1+z*z/n)
 a['32B verifier',t]=dict(Correct=str(h),Percent=r['Percent'],Low=round(100*(m-w),1),High=round(100*(m+w),1))
fig,axes=plt.subplots(2,1,figsize=(7.2,6.65))
fig.subplots_adjust(left=.354,right=.868,top=.93,bottom=.087,hspace=.41)
for j,(ax,task,methods) in enumerate(zip(axes,['Concept','Category'],[['Archive','7B zero-shot','32B zero-shot','32B candidates only','32B candidates + examples','Refined workflow','32B verifier'],['Archive','7B zero-shot','32B zero-shot','32B candidates only','32B candidates + examples','32B calibrated','Nine-way vote','32B verifier']])):
 methods=[m for m in methods if (m,task) in a]
 col=['#155988','#006956'][j]
 ax.set_xlim(0,100);ax.set_ylim(len(methods)-.5,-.5)
 ax.set_xticks([0,20,40,60,80,100],['0%','20%','40%','60%','80%','100%']);ax.set_yticks(range(len(methods)),[{'Archive':'Archived labels','32B calibrated':'32B with calibration set','Refined workflow':'Refined concept workflow','Nine-way vote':'Vote across nine runs'}.get(m,m) for m in methods])
 ax.tick_params(length=0,pad=5,labelsize=9);ax.spines[:].set_visible(False);ax.grid(axis='x',color='#dee4e7',linewidth=.6);ax.set_axisbelow(True)
 ax.text(-.65,1.065,['A    Exact concept agreement','B    Category agreement'][j],transform=ax.transAxes,color=col,fontsize=11,weight='bold')
 ax.text(1.08,1.06,'n / 150',ha='center',transform=ax.transAxes,fontsize=9,weight='bold')
 for i,m in enumerate(methods):
  x=a[m,task];pct,lo,hi=map(float,[x['Percent'],x['Low'],x['High']]);color=col if i else '#52616c'
  ax.barh(i,pct,height=.54,color=color,alpha=.88)
  ax.errorbar(pct,i,xerr=[[pct-lo],[hi-pct]],fmt='o',mfc='white',mec='#111111',color='#111111',capsize=3,markersize=4,lw=1)
  ax.text(hi+2,i,f'{pct:.1f}%',va='center',fontsize=9)
  ax.text(108,i,x['Correct']+'/150',ha='center',va='center',fontsize=9)
from matplotlib import font_manager as fm
from pathlib import Path
for label in fig.findobj(matplotlib.text.Text):
 weight=label.get_weight()
 label.set_fontproperties(fm.FontProperties(fname=str(Path(matplotlib.get_data_path())/'fonts'/'ttf'/('DejaVuSans-Bold.ttf' if weight=='bold' else 'DejaVuSans.ttf')),size=label.get_fontsize()))
fig.savefig('Figure_2.png',dpi=400);fig.savefig('Figure_2.pdf');
if Path('../Private').is_dir():fig.savefig('../Private/check.png',dpi=95)
