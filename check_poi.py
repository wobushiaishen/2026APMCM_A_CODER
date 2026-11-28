import shapefile
from collections import Counter

r = shapefile.Reader('./data/hengzhou/guangxi-latest-free.shp/gis_osm_pois_free_1.shp')
fields = [f[0] for f in r.fields[1:]]
idx_f = fields.index('fclass')
idx_n = fields.index('name') if 'name' in fields else None

lon0, lat0, lon1, lat1 = 108.4, 22.2, 109.6, 23.2

cnt = Counter()
examples = {}
for sr in r.iterShapeRecords():
    p = sr.shape.points[0] if sr.shape.points else None
    if p is None:
        continue
    if not (lon0 <= p[0] <= lon1 and lat0 <= p[1] <= lat1):
        continue
    f = sr.record[idx_f]
    cnt[f] += 1
    if f not in examples:
        examples[f] = (sr.record[idx_n] if idx_n is not None else '') or ''

print('横州境内 POI fclass 分布:')
for f, n in cnt.most_common(30):
    print('  ' + str(f).ljust(30) + ' ' + str(n).rjust(5) + '  eg: ' + str(examples.get(f, ''))[:20])
print('总计:', sum(cnt.values()))
