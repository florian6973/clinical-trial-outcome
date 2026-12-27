import openpyxl,glob,json
w=openpyxl.load_workbook(glob.glob('../../December_revision/local_data/JAMIA_R1/Returned ratings/JAMIA_outcome_coding_Dec11.xlsx')[0],read_only=True,data_only=True)
a=[r[:4] for r in list(w['Category guide'].values)[4:] if r[1] and r[0]]
print([x[0] for x in a])
json.dump(a,open('guide_rows.json','w'))
