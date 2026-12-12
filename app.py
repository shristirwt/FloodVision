from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import io
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from src.processing import (ROOT, DATA, LABELS, COLORS, dataset_index,
                            align_pair, make_masks, difference, overlay)

st.set_page_config(page_title='FloodVision | SpaceNet8', page_icon='🌊', layout='wide')
css = ROOT / 'assets' / 'style.css'
if css.exists():
    st.markdown('<style>' + css.read_text(encoding='utf-8') + '</style>', unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def read_index(root):
    return dataset_index(root)

@st.cache_data(show_spinner=False, max_entries=4)
def read_pair(a, b, a_modified=None, b_modified=None):
    return align_pair(a, b)[:4]

@st.cache_data(show_spinner=False, max_entries=2)
def upload_pair(a, b):
    with TemporaryDirectory() as tmp:
        ap, bp = Path(tmp)/'pre.tif', Path(tmp)/'post.tif'
        ap.write_bytes(a); bp.write_bytes(b)
        return align_pair(ap, bp)[:4]

@st.cache_resource(show_spinner=False, max_entries=3)
def checkpoint_model(path, modified, size, device):
    from src.model import load_model
    return load_model(path, device)


def heading(title, subtitle):
    st.title(title)
    st.caption(subtitle)


def png(image):
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1)*255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format='PNG')
    return buf.getvalue()


def legend():
    for col, label, color in zip(st.columns(4), LABELS, COLORS):
        hx = '#'+''.join(f'{int(c*255):02x}' for c in color)
        col.markdown(f'<span style="color:{hx}">■</span> {label}', unsafe_allow_html=True)


def show_masks(masks, image, valid, prefix):
    legend()
    for i, col in enumerate(st.columns(4)):
        rgb = ((masks[i].astype(bool) & valid)[...,None]*COLORS[i]*255).astype(np.uint8)
        col.image(rgb, caption=LABELS[i], use_container_width=True)
    counts = (masks.astype(bool) & valid).sum(axis=(1,2))
    table = pd.DataFrame({'Category':LABELS,'Positive pixels':counts})
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption('Pixel counts are not building counts, road lengths or floodwater area. Masks may overlap.')
    img = overlay(image, masks, valid)
    st.image(img, caption='Infrastructure overlay', use_container_width=True)
    a,b = st.columns(2)
    a.download_button('Download overlay (PNG)', png(img), f'{prefix}_overlay.png', 'image/png', key=prefix+'_png')
    b.download_button('Download pixel statistics (CSV)', table.to_csv(index=False), f'{prefix}_statistics.csv', 'text/csv', key=prefix+'_csv')


def report_path(name):
    for p in (ROOT/'outputs'/name, ROOT/name):
        if p.is_file(): return p
    return None


def performance_page():
    heading('Model performance', 'Actual exported Kaggle experiment results · internal Germany evaluation')
    st.info('Only exported CSV values are displayed. No scores are simulated. These are preliminary experiments, not official SpaceNet8 challenge scores.')
    histories = {}
    for label, filename in [('Original U-Net','post_unet_history.csv'),('Weighted U-Net','weighted_unet_history.csv')]:
        path = report_path(filename)
        if path is None:
            st.warning(f'Missing {filename}. Copy it from Kaggle into outputs/.')
            continue
        try:
            df = pd.read_csv(path)
            required = ['Epoch','Train Loss','Validation Loss','Flooded Building IoU','Flooded Road IoU','Flood Mean IoU']
            if not set(required).issubset(df.columns):
                raise ValueError('Missing required history columns')
            df[required] = df[required].apply(pd.to_numeric, errors='raise')
            if df.empty or not np.isfinite(df[required].to_numpy()).all():
                raise ValueError('Empty or non-finite training history')
            df = df.sort_values('Epoch')
            histories[label] = df
            st.subheader(label)
            best = df.loc[df['Flood Mean IoU'].idxmax()]
            c = st.columns(3)
            c[0].metric('Best checkpoint epoch', f"{best['Epoch']:g}")
            c[1].metric('Flooded building IoU', f"{best['Flooded Building IoU']:.2%}")
            c[2].metric('Flooded road IoU', f"{best['Flooded Road IoU']:.2%}")
            left,right=st.columns(2)
            with left:
                st.markdown('**Training / validation loss**')
                st.line_chart(df.set_index('Epoch')[['Train Loss','Validation Loss']])
            with right:
                st.markdown('**Validation IoU**')
                st.line_chart(df.set_index('Epoch')[['Flooded Building IoU','Flooded Road IoU']])
            with st.expander('Epoch-wise results'):
                st.dataframe(df, hide_index=True, use_container_width=True)
        except Exception as e:
            st.error(f'{filename}: {e}')
    if histories:
        st.subheader('Best-checkpoint comparison')
        values = {}
        for name, df in histories.items():
            best = df.loc[df['Flood Mean IoU'].idxmax()]
            values[name] = [best['Flooded Building IoU'],best['Flooded Road IoU']]
        comp=pd.DataFrame(values,index=['Flooded buildings','Flooded roads'])
        st.bar_chart(comp)
        st.dataframe(comp)
        st.caption('Checkpoints selected by mean flooded-class validation IoU. Loss magnitudes are not directly comparable across different loss functions; original and weighted runs may differ in random initialization.')
    st.subheader('Traditional image differencing')
    for label, file in [('Overall results','traditional_overall_results.csv'),('Naive baseline comparison','traditional_baseline_comparison.csv')]:
        path=report_path(file)
        if path is None:
            st.caption(f'Not available: {file}')
        else:
            try:
                df=pd.read_csv(path)
                st.markdown(f'**{label}**')
                st.dataframe(df,hide_index=True,use_container_width=True)
                if 'Object' in df.columns:
                    numeric=df.set_index('Object').select_dtypes(include='number')
                    if not numeric.empty: st.bar_chart(numeric)
            except Exception as e: st.error(str(e))
    st.warning('Traditional scores use known infrastructure locations. U-Net scores include background and must locate infrastructure independently. Do not rank these two tasks by their IoU directly.')
    st.caption('No final held-out test score is claimed here.')


def overview():
    heading('FloodVision', 'Flooded Area and Infrastructure Detection | SpaceNet8 research prototype')
    st.markdown('Compare pre- and post-flood satellite imagery, inspect annotated infrastructure and run preliminary neural-network segmentation.')
    try:
        mapping,ref,paths=read_index(str(DATA))
        available=mapping[mapping['pre-event image'].isin(paths)&mapping['post-event image 1'].isin(paths)]
        c=st.columns(4)
        c[0].metric('Mapped tiles',len(mapping)); c[1].metric('Local image pairs',len(available)); c[2].metric('Reference rows',f'{len(ref):,}'); c[3].metric('Mask categories',len(LABELS))
        sample=available[available['label']=='0_28_63.geojson']
        if sample.empty: sample=available.head(1)
        if not sample.empty:
            row=sample.iloc[0]
            try:
                pa,pb=paths[row['pre-event image']],paths[row['post-event image 1']]
                a,_,b,_=read_pair(str(pa),str(pb),pa.stat().st_mtime_ns,pb.stat().st_mtime_ns)
                st.subheader('Example satellite image pair')
                left,right=st.columns(2)
                left.image(a,caption='Pre-event · '+row['label'],use_container_width=True)
                right.image(b,caption='Aligned post-event',use_container_width=True)
            except Exception as e: st.warning(f'Example unavailable: {e}')
    except Exception as e: st.warning(f'Dataset overview unavailable: {e}')
    st.subheader('Assessment workflow')
    st.markdown('**Paired imagery → Geospatial alignment → Change detection / U-Net → Infrastructure masks → Visual assessment**')
    st.markdown('**Phase 2 scope:** data preparation, traditional image differencing, preliminary post-event U-Net and weighted-loss U-Net, and local application integration.')
    legend()
    st.warning('Academic prototype. Preliminary predictions may miss flooded roads or incorrectly classify buildings. Not suitable for emergency routing or operational flood decisions.')


def methodology():
    heading('Methodology', 'Implemented work and remaining research')
    st.table(pd.DataFrame([
        ('Dataset','Germany training data only; primary post-event image'),
        ('Alignment','Rasterio resampling onto pre-event grid'),
        ('Targets','Reference WKT rasterized into four binary masks; 4-pixel road buffer'),
        ('Traditional baseline','Mean absolute RGB difference and threshold; known-infrastructure evaluation'),
        ('Training','Spatial split, 256 × 256 patches, weighted patch sampling'),
        ('Models','Post-event U-Net; standard and weighted BCE + Dice'),
        ('Application','Local Streamlit dashboard and patch-based model inference'),
        ('Future work','Temporal early fusion, Siamese features, multi-task learning, connectivity, robustness and held-out evaluation')],columns=['Stage','Approach']))
    st.markdown('**Limitations:** cloud cover, illumination, residual misregistration, provisional road width, sparse positive pixels, and missing image pixels. Flooded building labels indicate nearby flood exposure, not verified interior or structural damage. Full floodwater extent is not annotated by these masks.')

st.sidebar.title('FloodVision')
st.sidebar.caption('SPACENET8 · RESEARCH WORKSPACE')
page=st.sidebar.radio('Navigation',['Overview','Image Analysis','Change Detection','Ground Truth','AI Assessment','Model Performance','Methodology'])
if st.sidebar.button('Refresh local file index'):
    read_index.clear(); read_pair.clear(); st.session_state.pop('inference',None); st.rerun()
st.sidebar.caption('Phase 2 · Germany dataset')
if page=='Overview': overview(); st.stop()
if page=='Model Performance': performance_page(); st.stop()
if page=='Methodology': methodology(); st.stop()

heading(page, 'Germany | Paired optical satellite imagery | Academic prototype')
mode=st.sidebar.radio('Input source',['Germany dataset','Upload GeoTIFF pair'],index=0 if st.session_state.get('source_choice','Germany dataset')=='Germany dataset' else 1)
st.session_state['source_choice']=mode
reference_masks=None
try:
    if mode=='Germany dataset':
        mapping,ref,paths=read_index(str(DATA))
        available=mapping[mapping['pre-event image'].isin(paths)&mapping['post-event image 1'].isin(paths)]
        if available.empty: st.warning('No local pairs found. Add imagery under data/Germany_Training_Public.'); st.stop()
        tiles=available['label'].map(lambda x:Path(x).stem).tolist()
        preferred=st.session_state.get('tile_choice','0_28_63')
        tile=st.sidebar.selectbox('Geographic tile',tiles,index=tiles.index(preferred) if preferred in tiles else 0,key='selected_tile')
        st.session_state['tile_choice']=tile
        row=available[available['label']==tile+'.geojson'].iloc[0]
        a,b=paths[row['pre-event image']],paths[row['post-event image 1']]
        pre,original,post,metadata_valid=read_pair(str(a),str(b),a.stat().st_mtime_ns,b.stat().st_mtime_ns)
        pair_key=('dataset',str(a),str(b),a.stat().st_mtime_ns,b.stat().st_mtime_ns)
        st.caption(f'Tile {tile} · {len(available)} of {len(mapping)} mapped pairs available')
        if page=='Ground Truth':
            try: reference_masks=make_masks(ref,Path(row['pre-event image']).stem,*metadata_valid.shape)
            except ValueError as e: st.warning(f'Reference unavailable: {e}')
    else:
        a=st.sidebar.file_uploader('Pre-event GeoTIFF',type=['tif','tiff'],key='pre')
        b=st.sidebar.file_uploader('Post-event GeoTIFF',type=['tif','tiff'],key='post')
        st.info('Supply images of the same region and verify event order. No reference labels are assumed for uploads.')
        if a is None or b is None: st.stop()
        aa,bb=a.getvalue(),b.getvalue()
        pre,original,post,metadata_valid=upload_pair(aa,bb)
        pair_key=('upload',hashlib.sha256(aa).hexdigest(),hashlib.sha256(bb).hexdigest())
        tile='uploaded_pair'
except Exception as e:
    st.error(f'Image loading failed: {e}'); st.stop()

# A conservative diagnostic, not a verified nodata detector.
zero_pre=np.all(pre==0,axis=2)
zero_post=np.all(post==0,axis=2)
zero_suspect=metadata_valid & (zero_pre | zero_post)
exclude=st.sidebar.checkbox('Exclude exact-black RGB pixels',value=False,key='exclude_black',help='Optional heuristic for missing-data suspicion; may exclude real dark features. Does not change saved training masks.')
valid=metadata_valid & ~zero_suspect if exclude else metadata_valid.copy()
c=st.columns(4)
c[0].metric('Pre-event grid',f'{pre.shape[1]} × {pre.shape[0]}')
c[1].metric('Original post grid',f'{original.shape[1]} × {original.shape[0]}')
c[2].metric('Metadata overlap',f'{metadata_valid.mean():.1%}')
c[3].metric('Eligible area',f'{valid.mean():.1%}')
if zero_suspect.any():
    st.warning(f'{zero_suspect.sum()/metadata_valid.sum():.1%} of metadata-valid pixels are exactly black in either aligned image. This may indicate missing imagery; real dark pixels are also possible.')
if metadata_valid.mean()<.9: st.warning('Low metadata overlap; review this image pair.')
if not valid.any(): st.error('No eligible pixels after masking. Disable the optional filter or select another pair.'); st.stop()

if page=='Image Analysis':
    for col,img,title in zip(st.columns(3),[pre,original,post],['Pre-event','Original post-event','Aligned post-event']):
        col.image(img,caption=title,use_container_width=True)
    st.caption('Geospatial resampling does not remove clouds or guarantee exact visual registration.')
    st.subheader('Image quality diagnostics')
    st.dataframe(pd.DataFrame({'Diagnostic':['Pre-event exact-black pixels','Original post-event exact-black pixels','Aligned post-event exact-black pixels','Exact-black pixels within metadata overlap'], 'Percent of full respective grid':[100*zero_pre.mean(),100*np.all(original==0,axis=2).mean(),100*zero_post.mean(),100*zero_suspect.mean()]}),hide_index=True,use_container_width=True)
    a,b=st.columns(2)
    a.image(zero_suspect.astype(np.uint8)*255,caption='Suspected exact-black pixels (white)',use_container_width=True)
    b.image(valid.astype(np.uint8)*255,caption='Current eligible pixels (white)',use_container_width=True)
    st.caption('The optional exact-black filter is a visualization/evaluation heuristic only. Training data and checkpoints are unchanged.')
elif page=='Change Detection':
    threshold=st.sidebar.slider('Visual change threshold',0.01,0.60,0.15,0.01)
    d=difference(pre,post,valid); changed=(d>=threshold)&valid
    out=post.astype(np.float32)/255; out[changed]=.45*out[changed]+.55*np.array([1,0,0])
    st.metric('Eligible pixels above threshold',f'{changed.sum()/valid.sum():.2%}')
    # Fixed 0–1 intensity scale (not per-tile normalization).
    from matplotlib import colormaps
    heat=(colormaps['hot'](d)[...,:3]*255).astype(np.uint8); heat[~valid]=0
    for col,img,title in zip(st.columns(3),[heat,changed.astype(np.uint8)*255,out],['Change intensity (0–1)','Binary change mask','Visual changes overlay']):
        col.image(img,caption=title,use_container_width=True)
    st.download_button('Download change overlay',png(out),f'{tile}_change.png','image/png')
    st.warning('Visual change is not confirmed flooding. Clouds, shadows and lighting can cause false detections.')
elif page=='Ground Truth':
    if reference_masks is None: st.info('Ground truth is available for matching labelled dataset tiles only.')
    else:
        st.info('Reference CSV annotations, not model predictions. Road masks use a provisional 4-pixel buffer on either side.')
        show_masks(reference_masks,post,valid,f'{tile}_truth')
elif page=='AI Assessment':
    st.warning('Preliminary post-event-only U-Net. Not suitable for operational flood decisions.')
    files=sorted((ROOT/'models').glob('*.pth'))
    if not files: st.info('Copy your trained 3-channel U-Net .pth checkpoint into models/.'); st.stop()
    ck=st.selectbox('Local checkpoint (3-channel U-Net)',files,format_func=lambda p:p.name)
    threshold=st.sidebar.slider('U-Net probability threshold',0.05,0.95,0.50,0.05)
    key=(pair_key,str(ck),ck.stat().st_mtime_ns,ck.stat().st_size)
    if st.button('Run U-Net inference',type='primary'):
        try:
            import torch
            from src.model import predict
            device='cuda' if torch.cuda.is_available() else 'cpu'
            with st.spinner('Running patch-wise inference...'):
                model=checkpoint_model(str(ck),ck.stat().st_mtime_ns,ck.stat().st_size,device)
                probs=predict(model,post,metadata_valid)
            st.session_state['inference']={'key':key,'probs':probs,'device':device}
        except Exception as e:
            st.session_state.pop('inference',None)
            st.error(f'Inference failed: {e}')
    saved=st.session_state.get('inference')
    if saved and saved['key']==key:
        st.caption(f"Checkpoint: {ck.name} | Device: {saved['device']} | Threshold: {threshold:.2f}")
        st.caption('Threshold and display-mask changes reuse the same model probabilities. No ground-truth masks are used as input.')
        show_masks((saved['probs']>=threshold)&valid,post,valid,f'{tile}_prediction')
    else: st.info('Run inference for this image pair and checkpoint. Changing the pair or model requires a new run.')
