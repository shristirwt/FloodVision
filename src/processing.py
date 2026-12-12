from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
from affine import Affine
from shapely import wkt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'Germany_Training_Public'
LABELS = ('Non-flooded buildings', 'Flooded buildings', 'Non-flooded roads', 'Flooded roads')
COLORS = np.array([[.12,.85,.24],[1,.12,.12],[1,.86,.05],[.05,.65,1]], dtype=np.float32)
KEYS = ('non_flooded_buildings','flooded_buildings','non_flooded_roads','flooded_roads')

def dataset_index(root=DATA):
    root = Path(root)
    def locate(name):
        found = list(root.rglob(name))
        if len(found) != 1:
            raise ValueError(f'Expected exactly one {name}, found {len(found)}')
        return found[0]
    mapping = pd.read_csv(locate('Germany_Training_Public_label_image_mapping.csv'))
    reference = pd.read_csv(locate('Germany_Training_Public_reference.csv'), keep_default_na=False)
    paths = {}
    for p in root.rglob('*.tif'):
        if p.name in paths: raise ValueError(f'Duplicate TIFF name: {p.name}')
        paths[p.name] = p
    return mapping, reference, paths

def align_pair(pre_path, post_path):
    with rasterio.open(pre_path) as a, rasterio.open(post_path) as b:
        if not a.crs or not b.crs: raise ValueError('Both GeoTIFFs must have a CRS.')
        if a.count < 3 or b.count < 3: raise ValueError('Both images need at least three RGB bands.')
        if any(d != 'uint8' for d in (*a.dtypes[:3], *b.dtypes[:3])):
            raise ValueError('This baseline expects 8-bit RGB SpaceNet8 images.')
        pre, original = a.read([1,2,3]), b.read([1,2,3])
        aligned = np.zeros_like(pre)
        valid_post = np.zeros(a.shape, np.uint8)
        for i in range(3):
            reproject(rasterio.band(b, i+1), aligned[i], src_transform=b.transform, src_crs=b.crs, dst_transform=a.transform, dst_crs=a.crs, resampling=Resampling.bilinear)
        reproject(b.dataset_mask(), valid_post, src_transform=b.transform, src_crs=b.crs, dst_transform=a.transform, dst_crs=a.crs, resampling=Resampling.nearest)
        valid = (a.dataset_mask()>0) & (valid_post>0)
        if not valid.any(): raise ValueError('No valid geographic overlap. Select matching image pairs.')
        profile = a.profile.copy()
    return pre.transpose(1,2,0), original.transpose(1,2,0), aligned.transpose(1,2,0), valid, profile

def make_masks(reference, image_id, height, width):
    subset = reference[reference.ImageId == image_id]
    if subset.empty: raise ValueError(f'No reference rows for {image_id}')
    shapes = [[] for _ in range(4)]
    for _, row in subset.iterrows():
        value = str(row.Wkt_Pix).strip()
        if not value: continue
        geom = wkt.loads(value)
        if geom.is_empty: continue
        status = str(row.Flooded).strip().lower()
        if status not in ('true','false'): raise ValueError('Unknown flood status on non-empty geometry')
        if row.Object not in ('Building','Road'): raise ValueError(f'Unknown object: {row.Object}')
        road = row.Object == 'Road'
        channel = 2*int(road) + int(status=='true')
        shapes[channel].append((geom.buffer(4) if road else geom,1))
    return np.stack([rasterize(s, out_shape=(height,width), transform=Affine.identity(), dtype='uint8') if s else np.zeros((height,width),np.uint8) for s in shapes])

def difference(pre, post, valid):
    d = np.abs(pre.astype(np.float32)-post.astype(np.float32)).mean(axis=2)/255
    d[~valid] = 0
    return d

def overlay(image, masks, valid, alpha=.65):
    out = image.astype(np.float32)/255
    for i in (0,2,1,3):
        sel = masks[i].astype(bool) & valid
        out[sel] = (1-alpha)*out[sel]+alpha*COLORS[i]
    return np.clip(out,0,1)

def prepare_all(root=DATA, output=ROOT/'outputs'):
    mapping, reference, paths = dataset_index(root)
    output = Path(output)
    aligned_dir, mask_dir = output/'aligned_germany', output/'germany_masks'
    aligned_dir.mkdir(parents=True,exist_ok=True); mask_dir.mkdir(parents=True,exist_ok=True)
    results=[]
    for _, row in mapping.iterrows():
        tile=Path(row['label']).stem
        try:
            pre, _, post, valid, profile=align_pair(paths[row['pre-event image']], paths[row['post-event image 1']])
            m=make_masks(reference, Path(row['pre-event image']).stem, *valid.shape)
            profile.update(count=3,dtype='uint8',nodata=None,compress='lzw')
            with rasterio.open(aligned_dir/f'{tile}_aligned.tif','w',**profile) as dst:
                dst.write(post.transpose(2,0,1)); dst.write_mask(valid.astype(np.uint8)*255)
            np.savez_compressed(mask_dir/f'{tile}.npz', **dict(zip(KEYS,m)), valid_overlap=valid, building_conflict=(m[0]>0)&(m[1]>0), road_conflict=(m[2]>0)&(m[3]>0))
            results.append({'Tile':tile,'Status':'Success','Valid Overlap (%)':100*valid.mean(), **dict(zip(['Non-Flooded Building Pixels','Flooded Building Pixels','Non-Flooded Road Pixels','Flooded Road Pixels'],map(int,m.sum(axis=(1,2)))) )})
        except Exception as e: results.append({'Tile':tile,'Status':'Failed','Error':str(e)})
    report=pd.DataFrame(results); report.to_csv(output/'preprocessing_report.csv',index=False)
    return report
