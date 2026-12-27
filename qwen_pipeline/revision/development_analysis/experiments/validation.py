import zipfile,hashlib,json,csv
with zipfile.ZipFile('cometa.zip') as z:
 assert z.testzip() is None
 for path,file in [('COMETA_id_sf_dictionary.txt','terms.txt'),('splits/stratified_general/test.csv','stratified_general.csv')]:
  assert z.read('cometa/'+path)==open(file,'rb').read()
print('COMETA verified')
print('Liu distinct names',len(set(x[0] for x in json.load(open('liu.json')))))
assert len(set(x[0] for x in json.load(open('liu.json'))))==217
