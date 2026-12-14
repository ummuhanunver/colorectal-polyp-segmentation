from pathlib import Path
from io import BytesIO
import hashlib
import streamlit as st
from PIL import Image
import numpy as np
import pandas as pd
from inference import MODELS, WEIGHTS, predict, render
from evaluation import evaluate, wipe

st.set_page_config(page_title='PolypVision / Studio', layout='wide', initial_sidebar_state='collapsed')
st.markdown('<style>'+ (Path(__file__).parent/'assets/style.css').read_text(encoding='utf-8')+'</style>', unsafe_allow_html=True)
st.markdown('<div class="brand">◉ &nbsp; polypvision<span> / RESEARCH STUDIO</span></div>', unsafe_allow_html=True)
page = st.radio('Workspace', ['Studio','Compare','Analytics','Failure Analysis','About'], horizontal=True, label_visibility='collapsed')
st.markdown('<div class="hero"><div class="kicker">COMPUTER VISION / RESEARCH EDITION</div><h1>'+ {'Studio':'See beyond the surface.','Compare':'Four models. One image.','Analytics':'Measure what matters.','Failure Analysis':'Beyond the prediction.','About':'Behind the pixels.'}[page]+'</h1><p>Colorectal polyp segmentation · U-Net research workspace</p></div>', unsafe_allow_html=True)

def download(col, im, label, key):
    buf=BytesIO(); im.save(buf,format='PNG')
    col.download_button('Save '+label,buf.getvalue(),label.lower()+'.png','image/png',key=key)

if page == 'About':
    st.write('Kvasir-SEG · 1,000 images and masks · two architectures · four training configurations.')
    st.write('Research only. Predictions are not clinical diagnoses.')
elif page == 'Analytics':
    st.subheader('Current image evaluation')
    rows=st.session_state.get('evaluation_rows',[])
    if rows:
        st.caption('Most recent evaluated image: '+st.session_state.get('evaluation_name','')+' · not aggregate test performance')
        st.dataframe(rows,hide_index=True,use_container_width=True)
        st.bar_chart(pd.DataFrame(rows).set_index('Model')[['Dice','IoU']], color=['#82E7BD','#64A0FF'])
        st.caption('Scores range from 0 to 1.')
        st.download_button('Export CSV', pd.DataFrame(rows).to_csv(index=False), 'image_metrics.csv', 'text/csv')
    else: st.info('Upload a matching reference mask in Studio or Compare to calculate metrics.')
    st.subheader('Held-out test performance')
    base=Path(__file__).parent/'results'
    df=pd.read_csv(base/'test_metrics.csv')
    st.caption('Notebook evaluation outputs · 150 held-out images · 256 × 256 · threshold 0.5')
    st.warning('Notebook discrepancy: U-Net BCE direct evaluation reports 0.3753 Dice / 0.2737 IoU; final summary lists 0.4175 / 0.3133. Direct evaluation is displayed pending team confirmation.')
    st.dataframe(df,hide_index=True,use_container_width=True)
    st.bar_chart(df.set_index('Model'),color=['#82E7BD','#64A0FF'])
    st.download_button('Export held-out metrics',df.to_csv(index=False),'test_metrics.csv','text/csv')
    st.subheader('Training history')
    history=pd.read_csv(base/'training.csv')
    selected=st.selectbox('Experiment',list(MODELS))
    st.line_chart(history[history.Model==selected].set_index('Epoch')[['Training','Validation']])
    st.caption('Loss magnitudes across different loss definitions are not directly comparable.')
    st.download_button('Export training history',history.to_csv(index=False),'training.csv','text/csv')
elif page == 'Failure Analysis':
    st.subheader('Held-out examples from the notebook')
    st.caption('Residual U-Net + BCE + Dice · four lowest-Dice examples from the original test evaluation.')
    st.image(str(Path(__file__).parent/'results/worst_examples.png'),use_container_width=True)
    st.subheader('Inspect your own image')
    st.caption('Small polyp is defined here as reference coverage below 5% (exploratory threshold, not a clinical definition). Boundary band is a 3-pixel radius at 256 × 256.')
    im=st.file_uploader('Endoscopy image',type=['jpg','jpeg','png'],key='failure_im')
    ref=st.file_uploader('Matching reference mask',type=['jpg','jpeg','png'],key='failure_ref')
    model=st.selectbox('Model',list(MODELS),index=3,key='failure_model')
    if im and ref:
        image=Image.open(BytesIO(im.getvalue())).convert('RGB'); reference=Image.open(BytesIO(ref.getvalue())).convert('L')
        if image.size!=reference.size: st.error('Image and reference dimensions differ.')
        elif st.button('Inspect errors',type='primary'):
            from evaluation import failure_metrics
            image=image.resize((256,256)); reference=reference.resize((256,256),Image.Resampling.NEAREST)
            with st.spinner('Analyzing errors…'): mask,overlay=render(image,predict(image,model),.5,.45)
            dice,iou,error=evaluate(mask,reference); metrics=failure_metrics(mask,reference)
            a,b,c=st.columns(3); a.image(image,caption='Original'); b.image(reference,caption='Reference'); c.image(error,caption='Error map')
            a,b,c=st.columns(3); a.metric('Dice',f'{dice:.2%}'); b.metric('Reference coverage',f"{metrics['coverage']:.2%}"); c.metric('Boundary error',f"{metrics['boundary_error']:.2%}" if metrics['boundary_error'] is not None else 'N/A')
            st.write('Small polyp' if 0<metrics['coverage']<.05 else 'Not classified as small')
            st.caption('Boundary error measures disagreement near the annotated contour; unclear boundaries require visual review. Mint: TP · Red: FP · Blue: FN.')
            st.download_button('Export failure metrics',pd.DataFrame([dict(Model=model,Dice=dice,IoU=iou,**metrics)]).to_csv(index=False),'failure.csv','text/csv')
else:
    left,right=st.columns([1,2.6],gap='large')
    with left:
        st.caption('01 / INPUT')
        upload=st.file_uploader('Endoscopy image',type=['png','jpg','jpeg'],key='image_'+page)
        ref=st.file_uploader('Reference mask (optional)',type=['png','jpg','jpeg'],key='ref_'+page)
        name=st.selectbox('Model',list(MODELS),index=3) if page=='Studio' else None
        with st.expander('Fine tuning',expanded=False):
            threshold=st.slider('Mask threshold',.1,.9,.5,.05)
            opacity=st.slider('Overlay intensity',0,100,45)/100
        names=[name] if name else list(MODELS)
        missing=[n for n in names if not (WEIGHTS/MODELS[n][1]).is_file()]
        if missing: st.warning('Missing model weights: '+', '.join(missing))
        run=st.button('Analyze image',type='primary',disabled=upload is None or bool(missing),use_container_width=True)
    with right:
        st.caption('02 / ANALYSIS')
        if upload is None:
            st.markdown('<div class="empty">◎<br><strong>Your canvas awaits.</strong><br>Upload an endoscopy image to begin.</div>',unsafe_allow_html=True)
        else:
            try:
                raw=upload.getvalue(); image=Image.open(BytesIO(raw)).convert('RGB')
                reference=Image.open(BytesIO(ref.getvalue())).convert('L') if ref else None
            except Exception:
                st.error('Unable to open image or mask.'); st.stop()
            if reference is not None and reference.size!=image.size:
                st.warning('Reference dimensions do not match the image. Metrics disabled.'); reference=None
            key=(hashlib.sha256(raw).hexdigest(),tuple(names))
            if run:
                st.session_state.pop('prediction_'+page,None)
                try:
                    with st.spinner('Running segmentation…'):
                        st.session_state['prediction_'+page]=(key,{n:predict(image,n) for n in names})
                except Exception as e: st.error(f'Inference failed: {e}')
            saved=st.session_state.get('prediction_'+page)
            if saved and saved[0]==key:
                rows=[]
                outputs={}
                for n,prob in saved[1].items():
                    mask,overlay=render(image,prob,threshold,opacity)
                    dice=iou=error=None
                    if reference is not None:
                        dice,iou,error=evaluate(mask,reference)
                        rows.append({'Model':n,'Dice':dice,'IoU':iou})
                    outputs[n]=(mask,overlay,error,dice,iou)
                if rows:
                    st.session_state['evaluation_rows']=rows
                    st.session_state['evaluation_name']=upload.name
                else:
                    st.session_state.pop('evaluation_rows',None)
                if page=='Compare':
                    with st.expander('Source images'):
                        a,b=st.columns(2)
                        a.image(image,caption='Original',use_container_width=True)
                        if reference is not None: b.image(reference,caption='Ground truth',use_container_width=True)
                    mode=st.radio('Display', ['Mask','Overlay']+(['Error map'] if reference is not None else []),horizontal=True,key='compare_mode')
                    best=max((r['Dice'] for r in rows),default=None)
                    if best is not None:
                        winners=[r['Model'] for r in rows if abs(r['Dice']-best)<1e-12]
                        st.success('Best on this image: '+', '.join(winners))
                    for offset in range(0,len(outputs),2):
                        cols=st.columns(2)
                        for col,(n,(mask,overlay,error,dice,iou)) in zip(cols,list(outputs.items())[offset:offset+2]):
                            with col:
                                with st.container(border=True):
                                    st.markdown('**'+n+'**')
                                    st.image({'Mask':mask,'Overlay':overlay,'Error map':error}[mode],use_container_width=True)
                                    if dice is not None:
                                        a,b=st.columns(2); a.metric('Dice',f'{dice:.2%}'); b.metric('IoU',f'{iou:.2%}')
                                    download(st,mask if mode=='Mask' else overlay if mode=='Overlay' else error,mode,n+mode)
                    if rows:
                        df=pd.DataFrame(rows)
                        st.dataframe(df,hide_index=True,use_container_width=True)
                        st.download_button('Export comparison CSV',df.to_csv(index=False),'comparison.csv','text/csv')
                else:
                    n,(mask,overlay,error,dice,iou)=next(iter(outputs.items()))
                    st.markdown('**'+n+'**')
                    if dice is not None:
                        a,b=st.columns(2); a.metric('Dice',f'{dice:.2%}'); b.metric('IoU',f'{iou:.2%}')
                    images={'Original':image,'Mask':mask,'Overlay':overlay}
                    if reference is not None: images.update({'Ground truth':reference,'Error map':error})
                    mode=st.radio('Display',list(images)+['Before / After'],horizontal=True,key='studio_mode')
                    if mode=='Before / After':
                        position=st.slider('Overlay reveal',0,100,50)
                        shown=wipe(image,overlay,position)
                    else: shown=images[mode]
                    st.image(shown,use_container_width=True)
                    a,b=st.columns(2); download(a,mask,'Mask','studio_mask'); download(b,overlay,'Overlay','studio_overlay')
                    st.caption(f'Predicted mask coverage: {np.mean(np.asarray(mask)>127):.1%} · not a confidence score')
                if reference is not None:
                    st.caption('Error map: Mint = true positive · Red = false positive · Blue = false negative · Black = true negative')
            else:
                st.image(image,caption='Original image',width=420)
                st.caption('Select Analyze image to generate a prediction.')
st.markdown('<div class="foot">POLYPVISION / Academic research only · Not for clinical diagnosis</div>',unsafe_allow_html=True)
