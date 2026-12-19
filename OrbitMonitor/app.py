"""Start with streamlit run app.py in the extracted project directory."""
from io import BytesIO
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from orbit import ART, load_bundle, score, contributions, describe_alert

st.set_page_config(page_title='Orbit | Telemetry',page_icon='◉',layout='wide')
st.markdown("""
<style>
.block-container {padding-top:2.1rem; max-width:1580px;}
h1,h2,h3 {letter-spacing:-.035em}
[data-testid="stMetric"] {background:#fff;border:1px solid #dbe5ea;border-radius:14px;padding:14px 20px;}
[data-testid="stMetricValue"] {font-weight:630;letter-spacing:-.04em;}
[data-testid="stSidebar"] {border-right:1px solid #d6e4e9;}
.eyebrow {color:#076c71;font-size:12px;letter-spacing:.16em;font-weight:700;margin-bottom:4px;}
[data-testid="stVerticalBlockBorderWrapper"] {background:white;}
</style>
""",unsafe_allow_html=True)
TEAL,ALARM,INK,GRID = '#047b83','#d74b27','#14374d','#e0eaee'

@st.cache_resource
def models(version):
    return load_bundle()

@st.cache_data(show_spinner=False,ttl=3600,max_entries=3)
def reference(version):
    table = pd.read_csv(ART/'reference.csv',dtype={'segment':str},parse_dates=['start'],index_col='segment')
    sv = pd.read_csv(ART/'shap.csv',dtype={'segment':str},index_col='segment')
    raw = pd.read_csv(ART/'holdout.csv.gz',dtype={'segment':str},parse_dates=['timestamp'])
    return table,sv,raw

def chart(fig,height=300,left=10):
    fig.update_layout(height=height,margin=dict(l=left,r=18,t=12,b=10),showlegend=False,
        font=dict(color=INK,size=12),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
        hoverlabel=dict(bgcolor='#ffffff',font_color=INK))
    fig.update_yaxes(gridcolor=GRID,zerolinecolor=GRID)
    fig.update_xaxes(showgrid=False,zerolinecolor=GRID)
    st.plotly_chart(fig,width='stretch',config={'displaylogo':False,'scrollZoom':False})

def flag_panel(frame,th):
    ranked = frame[frame.score>=th].sort_values('score',ascending=False)
    table = contributions(frame,th)
    a,b,c = st.columns(3)
    a.metric('Segments scored',f'{len(frame):,}')
    b.metric('Alerts raised',f'{len(ranked):,}')
    c.metric('Alert rate',f'{len(ranked)/len(frame):.1%}')
    left,right = st.columns([1.9,1])
    with left:
        with st.container(border=True):
            st.subheader('Anomaly timeline')
            st.caption('Segment start in UTC  /  Orange points meet or exceed the cutoff')
            fig = go.Figure()
            for part,color,label in [(frame[frame.score<th],TEAL,'Below cutoff'),(ranked,ALARM,'Alert')]:
                fig.add_scatter(x=part.start,y=part.score,mode='markers',name=label,
                    marker=dict(color=color,size=8 if label=='Alert' else 6,opacity=.84),
                    text=part.channel.astype(str)+' · #'+part.index.astype(str),
                    hovertemplate='%{text}<br>%{x}<br>Score %{y:.4f}<extra></extra>')
            fig.add_hline(y=th,line_dash='dash',line_color=INK,annotation_text=f'{th:.4f}',annotation_position='top left')
            fig.update_yaxes(range=[-.04,1.09],tickformat='.0%')
            chart(fig)
    with right:
        with st.container(border=True):
            st.subheader('Alerts by channel')
            st.caption('Share of alerts within the current filter')
            t = table.iloc[::-1]
            bar = go.Figure(go.Bar(x=t.alert_share_pct,y=t.index,orientation='h',
                marker_color=TEAL,text=t.alerts.astype(str),textposition='outside',cliponaxis=False,
                hovertemplate='%{y}<br>%{x:.1f}% of alerts<extra></extra>'))
            bar.update_xaxes(range=[0,max(10,t.alert_share_pct.max()*1.2)],ticksuffix='%')
            bar.update_yaxes(type='category')
            chart(bar)
    with st.expander('Channel breakdown'):
        st.dataframe(table.round(4),width='stretch')
        st.caption('Blank precision or recall indicates an empty denominator. Ground truth is available only for the reference split.')
    return ranked

def drill(rowset,raw,sv):
    st.subheader('Segment inspection')
    sid = st.selectbox('Segment',rowset.index.tolist(),
        format_func=lambda k:f'#{k}   /   {rowset.loc[k,"channel"]}   /   {rowset.loc[k,"score"]:.4f}')
    r = describe_alert(rowset,sid)
    seg = raw[raw.segment==sid].reset_index(drop=True)
    left,right = st.columns([1.65,1])
    with left:
        st.markdown('**Raw signal**')
        fig = go.Figure(go.Scatter(x=seg.timestamp,y=seg.value,mode='lines',
                    line=dict(color=TEAL,width=2),hovertemplate='%{x}<br>Value %{y:.6g}<extra></extra>'))
        if r['signal_region'] is not None:
            lo,hi = r['signal_region']
            fig.add_vrect(x0=seg.timestamp.iloc[lo],x1=seg.timestamp.iloc[hi],line_width=0,fillcolor=ALARM,opacity=.16)
            st.caption(f'CNN flagged · strongest integrated gradients at samples {lo}–{hi} (zero-based)')
        elif r['cnn_flag']:
            st.caption('CNN flagged · no signal gradient above tolerance')
        else:
            st.caption('CNN below its own cutoff · no region highlighted')
        chart(fig,255)
    with right:
        st.markdown('**XGBoost feature contributions**')
        st.caption('TreeSHAP in log-odds · orange raises the XGBoost score')
        v = sv.loc[sid]
        top = v.loc[v.abs().nlargest(7).index][::-1]
        fig = go.Figure(go.Bar(y=top.index,x=top.values,orientation='h',
            marker_color=[ALARM if i>0 else TEAL for i in top],hovertemplate='%{y}<br>%{x:+.3f}<extra></extra>'))
        chart(fig,255)
    st.caption('These explain the XGBoost and CNN branches separately. A highlighted region indicates model sensitivity, not a confirmed fault location.')

if not (ART/'orbit.joblib').is_file():
    st.error('Missing model files. Extract the full project archive or run the training notebook first.')
    st.stop()
version = (ART/'orbit.joblib').stat().st_mtime_ns
pack = models(version)
with st.sidebar:
    st.markdown('<div class="eyebrow">◉ &nbsp; O R B I T</div>',unsafe_allow_html=True)
    st.header('Monitor controls')
    mode = st.radio('Data source',['Official hold-out','Upload readings'])
    if mode=='Upload readings':
        upload = st.file_uploader('Raw segments',type=['csv'])
        st.caption('Include segment, channel, sampling, timestamp and value. Use one ID per complete segment. Extra labels are ignored.')
        if not upload:
            st.info('Choose a CSV to start scoring.')
            st.stop()
        try:
            # Keep user uploads in the current session only.
            token = (version,upload.file_id)
            if st.session_state.get('token')!=token:
                with st.spinner('Scoring complete segments…'):
                    data = pd.read_csv(BytesIO(upload.getvalue()),dtype={'segment':str,'channel':str})
                    st.session_state.last_result = score(data,pack)
                    st.session_state.token = token
            scored,sv,raw = st.session_state.last_result
        except (ValueError,TypeError,OverflowError,UnicodeError) as err:
            st.error(str(err))
            st.stop()
    else:
        scored,sv,raw = reference(version)
    options = sorted(scored.channel.unique())
    selected = st.multiselect('Channels',options,placeholder='All channels',key='channels'+mode)
    th = st.slider('Alert threshold',0.,1.,float(pack['threshold']),step=.001,format='%.5f',key='cutoff')
    st.caption(f"OOF threshold {pack['threshold']:.5f} · Scores ≥ threshold raise an alert.")
    def reset():
        st.session_state.cutoff = float(pack['threshold'])
    st.button('Restore tuned threshold',on_click=reset,width='stretch')
    st.divider()
    st.caption('MODEL')
    st.write('XGBoost + CNN · calibrated mean' if pack['winner']=='Mean' else pack['winner'])
    st.caption('Complete segments only. The score is available after the last reading.')
frame = scored[scored.channel.isin(selected)] if selected else scored
st.markdown('<div class="eyebrow">SATELLITE TELEMETRY &nbsp; / &nbsp; SEGMENT REVIEW</div>',unsafe_allow_html=True)
st.title('Anomaly monitor')
st.caption(f"{mode}   •   {frame.channel.nunique()} channels   •   {frame.start.min():%d %b %Y} – {frame.start.max():%d %b %Y} UTC")
unseen = set(frame.channel)-set(pack['prep']['enc'].categories_[0])
if unseen:
    st.warning('Unseen channels use an all-zero channel code. Validate these scores before acting.')
if not frame.sampling.isin([1,5]).all():
    st.warning('Sampling intervals outside the training range of 1 or 5 seconds may reduce reliability.')
alerts = flag_panel(frame,th)
export = alerts.copy()
export['threshold'] = th
# Neutralize spreadsheet formulas in user-provided identifiers in the downloadable file.
export = export.reset_index()
for col in ['segment','channel']:
    export[col] = export[col].astype(str).str.replace(r'^(?=\s*[=+@-])',"'",regex=True)
st.sidebar.download_button('Download alerts CSV',export.to_csv(index=False).encode(),'orbit_alerts.csv','text/csv',width='stretch')
st.subheader('Alert queue')
if len(alerts):
    cols = ['channel','score','start','top_features','cnn_flag','region_start','region_end']
    if 'anomaly' in alerts:
        cols += ['anomaly']
    st.dataframe(alerts[cols],column_config={'score':st.column_config.NumberColumn('Score',format='%.5f'),
        'top_features':st.column_config.TextColumn('Top XGBoost features',width='large')},width='stretch',height=245)
else:
    st.info('No alerts at this threshold. Inspect any segment below.')
with st.container(border=True):
    drill(alerts if len(alerts) else frame,raw,sv)
