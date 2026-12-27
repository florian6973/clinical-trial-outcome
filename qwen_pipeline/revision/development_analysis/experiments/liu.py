import openpyxl,glob,collections,json
w=openpyxl.load_workbook(glob.glob('../../December_revision/local_data/JAMIA_R1/analysis/liu_reference/*.xlsx')[0],read_only=True,data_only=True)
a=list(list(w)[0].values)[1:]
print(len(a),len(set(x[0] for x in a)))
for i in [2,5,6,8,9]:print(i,len(set(x[i] for x in a)),sum(not x[i] for x in a))
print(len(set((x[8],x[5]) for x in a)))
json.dump([[str(x[8]),str(x[5]),str(x[6])] for x in a],open('liu.json','w'))
