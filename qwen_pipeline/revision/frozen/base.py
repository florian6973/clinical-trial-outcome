import re,unicodedata
# Development vocabulary, informed by the observed disagreements. Same function on both sides.
aliases={
 'ast':'aspartate aminotransferase','alt':'alanine aminotransferase','uacr':'urine albumin to creatinine ratio','bmd':'bone mineral density','ecg':'electrocardiogram','ldl c':'ldl cholesterol','abc c':'aberrant behavior checklist community edition','koos':'knee injury and osteoarthritis outcome score','bcva':'best corrected visual acuity','mos':'medical outcomes study','panss':'positive and negative syndrome scale','vas':'visual analog scale','egfr':'estimated glomerular filtration rate','hba1c':'hemoglobin a1c','sbp':'systolic blood pressure','dbp':'diastolic blood pressure','eq 5d 5l':'euroqol 5 dimension 5 level','metastases':'metastasis','attempts':'attempt','scores':'score','events':'event','titers':'titer','levels':'level','visits':'visit','responses':'response','urinary':'urine'}
def canonical(s):
 s=unicodedata.normalize('NFKC',s).casefold().strip()
 s=re.sub(r'\s*\((?:cmax|auc)\)$','',s)
 s=re.sub(r'(?<=[a-z0-9])[‐‑–—-](?=[a-z])|(?<=[a-z])-(?=\d)',' ',s)
 s=' '.join(s.split())
 for a,b in aliases.items():s=re.sub(r'\b'+a+r'\b',b,s)
 s=re.sub(r'^(?:percent |absolute )?change from baseline in ','',s)
 s=re.sub(r'^number of (?:participants|patients|subjects) with ','',s)
 s=re.sub(r'^(?:[a-z]+(?:tinib|mab|nib|zumab|sonide|statin|gliflozin|gliptin|prazole|cycline)) (?=(?:half life|trough concentration|peak concentration|plasma concentration)$)','',s)
 s=re.sub(r' level$','',s) if re.fullmatch(r'(?:oxygen saturation|aspartate aminotransferase|alanine aminotransferase|insulin|total bilirubin|hemoglobin|glucose|plasma glucagon) level',s) else s
 return s
