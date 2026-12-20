"""Run with: python -m streamlit run PS03_Telemetry_Dashboard.py"""
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from html import escape
import plotly.graph_objects as go
import streamlit as st

COLORS = {"Normal": "#48c6bc", "Abnormal": "#ff9065"}
GROUPS = list(COLORS)
KEY = ["channel", "segment"]
HERE = Path(__file__).resolve().parent


def csv_source(name):
    upload = st.sidebar.file_uploader(name, type="csv")
    if upload is not None:
        return upload.getvalue()
    path = HERE / name
    return path.read_bytes() if path.is_file() else None


@st.cache_data(max_entries=2,show_spinner="Reading telemetry and matching segment features…")
def load_data(raw_bytes, feature_bytes):
    readings = pd.read_csv(BytesIO(raw_bytes),dtype=dict.fromkeys(KEY,str))
    features = pd.read_csv(BytesIO(feature_bytes),dtype=dict.fromkeys(KEY,str))
    for frame, required, name in [
        (readings, KEY + ["timestamp", "value", "anomaly"], "segments.csv"),
        (features, KEY + ["anomaly", "std", "n_peaks", "len"], "dataset.csv"),
    ]:
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {', '.join(sorted(missing))}")
        if frame.empty or frame[KEY].isna().any().any():
            raise ValueError(f"{name} is empty or contains missing channel/segment IDs.")
        frame["anomaly"] = pd.to_numeric(frame["anomaly"], errors="coerce")
        if not frame["anomaly"].isin([0, 1]).all():
            raise ValueError(f"{name} needs binary 0/1 anomaly flags.")
    readings["timestamp"] = pd.to_datetime(readings["timestamp"], utc=True, errors="coerce", format="mixed")
    readings["value"] = pd.to_numeric(readings["value"], errors="coerce")
    if readings["timestamp"].isna().any() or not np.isfinite(readings["value"]).all():
        raise ValueError("Correct missing or invalid timestamps and readings before plotting.")
    if features.duplicated(KEY).any() or readings.duplicated(KEY + ["timestamp"]).any():
        raise ValueError("Check duplicate segment summaries or timestamps within a segment.")
    records = readings.groupby(KEY).agg(
        start=("timestamp", "min"), end=("timestamp", "max"), samples=("value", "size"),
        raw_flag=("anomaly", "first"), flag_count=("anomaly", "nunique"),
    ).reset_index()
    windows = features.merge(records, on=KEY, how="outer", validate="one_to_one", indicator=True)
    if not windows["_merge"].eq("both").all():
        raise ValueError("The two files contain different channel/segment IDs.")
    if (windows["flag_count"].ne(1) | windows["anomaly"].ne(windows["raw_flag"])).any():
        raise ValueError("Anomaly flags disagree within a segment or between the two files.")
    if windows["samples"].ne(windows["len"]).any():
        raise ValueError("Some segment lengths disagree with the number of telemetry readings.")
    windows["Class"] = windows["anomaly"].map({0: "Normal", 1: "Abnormal"})
    return readings.sort_values(KEY + ["timestamp"]), windows.sort_values("start")


TEAL,ORANGE=COLORS.values()
TEXT,MUTED,GRID='#ecf5ff','#a6bad0','#27364a'
STYLE="""<style>
.stApp{background:#0b111c;color:#edf4fb}
.block-container{max-width:1600px;padding-top:3.4rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#111b2b;border-right:1px solid #27364a}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding-top:2rem}
h1,h2,h3{letter-spacing:-.035em;color:#edf4fb}
h1{font-size:2.1rem!important;padding:.15rem 0!important}
h3{font-size:1.12rem!important;padding:.1rem 0!important}
[data-testid="stMetric"]{border-radius:13px;background:#142033;border:1px solid #29394f;padding:15px 18px}
[data-testid="stMetricLabel"]{color:#b1c7dc}
[data-testid="stMetricValue"]{font-size:2rem;font-weight:650;letter-spacing:-.035em}
[data-testid="stVerticalBlockBorderWrapper"]{background:#111b2b;border-radius:14px}
.eyebrow{color:#61d6c9;font-weight:700;letter-spacing:.17em;font-size:.73rem}
.strip{background:#122a32;border-left:3px solid #48c6bc;border-radius:4px 10px 10px 4px;
padding:14px 19px;font-size:.96rem;line-height:1.55;color:#e1f1f5}
.strip b{color:#6de1d5}
[data-testid="stCaptionContainer"]{color:#a6bad0}
</style>"""

def note(label,body):
    st.markdown(f'<div class="strip"><b>{escape(label)}</b> &nbsp; {escape(body)}</div>',unsafe_allow_html=True)

def plot(fig,height=310,legend=False):
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Arial, sans-serif',color=TEXT,size=12),height=height,
        margin=dict(l=4,r=22,t=12,b=6),showlegend=legend,
        legend=dict(orientation='h',y=1.03,yanchor='bottom',x=0),
        hoverlabel=dict(bgcolor='#152538',font_color=TEXT))
    fig.update_xaxes(automargin=True,gridcolor=GRID,zerolinecolor=GRID,tickfont_color=MUTED)
    fig.update_yaxes(automargin=True,gridcolor=GRID,zerolinecolor=GRID,tickfont_color=MUTED)
    st.plotly_chart(fig,width='stretch',theme=None,config={'displaylogo':False,'scrollZoom':False})

def export(df,title,name):
    out=df.copy()
    for k in out.select_dtypes(include=['object','string']):
        out[k]=out[k].astype('string').str.replace(r'^(?=\s*[=+@-])',"'",regex=True)
    st.download_button(title,out.to_csv(index=False).encode('utf-8-sig'),name,'text/csv')

def compare_channels(q):
    st.subheader('Segments by channel')
    mode=st.radio('Channel measure',['Volume','Abnormal rate'],horizontal=True,label_visibility='collapsed')
    rate=mode=='Abnormal rate'
    rows=q.sort_values('rate' if rate else 'total')
    f=go.Figure()
    if rate:
        f.add_bar(x=rows.rate,y=rows.index,orientation='h',marker_color=[ORANGE if n>=20 else '#839ab6' for n in rows.total],
            text=rows.rate.map('{:.1%}'.format),textposition='outside',cliponaxis=False,
            customdata=rows[['abnormal','total']].values,
            hovertemplate='%{y}<br>%{customdata[0]:,} of %{customdata[1]:,} abnormal · %{x:.1%}<extra></extra>')
        f.update_xaxes(tickformat='.0%',range=[0,1.18])
    else:
        for key,color in COLORS.items():
            f.add_bar(x=rows[key.lower()],y=rows.index,orientation='h',name=key,marker_color=color,
                      hovertemplate='%{y}<br>%{x:,} '+key.lower()+'<extra></extra>')
        f.update_layout(barmode='stack')
    f.update_yaxes(type='category',showgrid=False)
    plot(f,315,not rate)
    st.caption('Grey bars indicate fewer than 20 segments.' if rate else 'Bar length counts whole segments, regardless of their duration.')

def timeline(v):
    st.subheader('Segments over time')
    choice=st.radio('Count starts by',['Day','Week','Month'],horizontal=True,label_visibility='collapsed')
    periods=v.start.dt.tz_localize(None).dt.to_period({'Day':'D','Week':'W-SUN','Month':'M'}[choice])
    counts=v.groupby([periods,'Class']).size().unstack(fill_value=0).reindex(columns=GROUPS,fill_value=0)
    f=go.Figure()
    for label,color in COLORS.items():
        f.add_bar(x=counts.index.astype(str),y=counts[label],name=label,marker_color=color,
                  hovertemplate='%{x}<br>%{y:,} '+label.lower()+'<extra></extra>')
    f.update_layout(barmode='stack')
    f.update_xaxes(type='category',nticks=6,showgrid=False)
    plot(f,315,True)
    st.caption('UTC start dates. Only periods with recorded segments are shown.')
    if counts.Abnormal.sum():
        date=counts.Abnormal.idxmax()
        n=counts.loc[date,'Abnormal']
        st.write(f'{date} recorded {n:,} abnormal segments ({n/counts.Abnormal.sum():.1%} of those in view) and {counts.loc[date].sum()/len(v):.1%} of all segments in view.')

def heatmap(v,q):
    st.subheader('When do abnormal segments occur?')
    st.caption('Each cell shows the abnormal share for one channel and UTC start hour. Hover for counts. Blank cells have no observations.')
    view=v.assign(hour=v.start.dt.hour)
    grid=view.groupby(['channel','hour']).anomaly.agg(['sum','size'])
    def matrix(col):
        return grid[col].unstack().reindex(index=q.index,columns=range(24)).to_numpy(float)
    a,n=matrix('sum'),matrix('size')
    f=go.Figure(go.Heatmap(z=a/n,x=[f'{h:02d}:00' for h in range(24)],y=q.index,
        colorscale=[[0,'#1f5360'],[.45,'#547a8c'],[.75,'#cc815c'],[1,'#ff9b66']],
        zmin=0,zmax=1,xgap=3,ygap=3,hoverongaps=False,colorbar=dict(tickformat='.0%',thickness=10),
        customdata=np.stack([a,n],axis=-1),
        hovertemplate='%{y} · %{x} UTC<br>%{customdata[0]:.0f} of %{customdata[1]:.0f} abnormal (%{z:.1%})<extra></extra>'))
    f.update_yaxes(autorange='reversed',type='category',showgrid=False)
    f.update_xaxes(type='category',showgrid=False)
    plot(f,max(190,len(q)*30+86))
    st.caption('A high percentage can come from a single observation. Uneven recording schedules limit comparisons between hours.')

def overview(v):
    q=v.groupby('channel').agg(total=('anomaly','size'),abnormal=('anomaly','sum'),readings=('samples','sum'),
                               median_samples=('samples','median')).sort_values(['abnormal','total'],ascending=False)
    q['normal']=q.total-q.abnormal
    q['rate']=q.abnormal/q.total
    n=int(q.abnormal.sum())
    q['share_of_anomalies']=q.abnormal/n if n else np.nan
    if n:
        r=q.iloc[0]
        body=f'{q.index[0]} accounts for {r.abnormal:,.0f} of {n:,} abnormal segments ({r.share_of_anomalies:.1%}).'
        large=q[q.total>=20].sort_values('rate',ascending=False)
        if len(large) and large.abnormal.sum():
            t=large.iloc[0]
            body+=f' Among channels with at least 20 segments, {large.index[0]} has the highest abnormal rate at {t.rate:.1%} ({t.abnormal:,.0f}/{t.total:,.0f}).'
        note('Channel highlights',body)
    else:
        note('Current selection','All recorded segments in this range are labeled normal.')
    a,b=st.columns(2)
    with a,st.container(border=True):compare_channels(q)
    with b,st.container(border=True):timeline(v)
    with st.container(border=True):
        st.subheader('How much of the recorded data is abnormal?')
        proportions=[n/len(v),v.loc[v.anomaly==1,'samples'].sum()/v.samples.sum()]
        fig=go.Figure()
        for data,label,color in [(proportions,'Abnormal',ORANGE),(1-np.array(proportions),'Normal',TEAL)]:
            fig.add_bar(x=data,y=['Segments','Readings by segment label'],orientation='h',name=label,
                        text=[f'{p:.1%}' if p>.07 else '' for p in data],textposition='inside',
                        insidetextfont_color='#0b111c',marker_color=color,hovertemplate='%{x:.2%}<extra>'+label+'</extra>')
        fig.update_layout(barmode='stack')
        fig.update_xaxes(range=[0,1],tickformat='.0%')
        plot(fig,175,True)
        med=v.groupby('anomaly').samples.median()
        st.write(f'Abnormal segments make up {proportions[0]:.1%} of segments and contain {proportions[1]:.1%} of all readings.')
        if len(med)==2:
            st.caption(f'Median readings per segment: {med[1]:g} abnormal vs {med[0]:g} normal. Individual readings inherit the segment label. Sampling frequency and duration both affect these counts.')
    with st.container(border=True):heatmap(v,q)
    with st.expander('Channel detail and sampling intervals'):
        st.dataframe(q.style.format({'rate':'{:.1%}','share_of_anomalies':'{:.1%}','median_samples':'{:.1f}'},na_rep='—'),width='stretch')
        if 'sampling' in v:
            rates=v.groupby('sampling').anomaly.agg(segments='size',abnormal='sum',abnormal_share='mean')
            st.markdown('**Sampling interval in seconds**')
            st.dataframe(rates.style.format({'abnormal_share':'{:.1%}'}),width='stretch')
            st.caption('Channel mix and recording windows vary across intervals. Differences are descriptive.')
    a,b=st.columns(2)
    with a:export(q.reset_index(),'Download channel summary','ps03_channels.csv')
    with b:export(v,'Download filtered segments','ps03_segments.csv')

def signals(raw,v):
    channel=st.selectbox('Telemetry channel',sorted(v.channel.unique()))
    chosen=v[v.channel==channel]
    mode=st.radio('Time axis',['Seconds from segment start','Recorded time (UTC)'],horizontal=True)
    fig=go.Figure()
    parts=[]
    for col,label in zip(st.columns(2),GROUPS):
        options=chosen[chosen.Class==label].set_index('segment')
        if options.empty:
            col.caption(f'No {label.lower()} segments for this channel and date range.');continue
        names={sid:f'#{sid} · {start:%d %b %Y %H:%M:%S} UTC' for sid,start in options.start.items()}
        sid=col.selectbox(label+' segment',list(names),format_func=names.get,key=label+channel)
        p=raw[(raw.channel==channel)&(raw.segment==sid)]
        parts.append(p)
        x=(p.timestamp-p.timestamp.iloc[0]).dt.total_seconds() if mode.startswith('Seconds') else p.timestamp
        fig.add_scatter(x=x,y=p.value,name=label+' · #'+sid,line_color=COLORS[label],mode='lines+markers',marker_size=3,
                        customdata=p.timestamp.dt.strftime('%Y-%m-%d %H:%M:%S UTC'),
                        hovertemplate='%{customdata}<br>Value %{y:.6g}<extra>%{fullData.name}</extra>')
        col.caption(f'{len(p):,} readings  ·  {float(options.loc[sid,"n_peaks"]):g} peaks  ·  σ {float(options.loc[sid,"std"]):.4g}')
    fig.update_xaxes(title=mode)
    fig.update_yaxes(title='Telemetry value · source units',tickformat='.3~g')
    plot(fig,365,True)
    export(pd.concat(parts),'Download selected signals','ps03_signals.csv')
    with st.container(border=True):
        st.subheader('Feature distributions')
        fields=[k for k in ['std','mean','n_peaks','len','duration','skew','kurtosis','diff_var','diff2_var','smooth10_n_peaks','smooth20_n_peaks'] if k in chosen]
        feature=st.selectbox('Segment feature',fields)
        f=go.Figure()
        for label,color in COLORS.items():
            group=chosen[chosen.Class==label]
            if len(group):
                f.add_box(x=group[feature],name=label,orientation='h',marker_color=color,boxpoints='all',
                          jitter=.35,pointpos=0,text='#'+group.segment)
        plot(f,245)
        st.caption('All selected segments in the chosen channel. Each point represents one segment.')
        st.dataframe(chosen.groupby('Class')[feature].describe().round(10),width='stretch')

def main():
    st.set_page_config(page_title='PS03 · Satellite telemetry',layout='wide',page_icon='🛰️')
    st.markdown(STYLE,unsafe_allow_html=True)
    st.sidebar.markdown('<div class="eyebrow">PS03 &nbsp; / &nbsp; ENVISION</div>',unsafe_allow_html=True)
    st.sidebar.header('Data files')
    a,b=csv_source('segments.csv'),csv_source('dataset.csv')
    st.markdown('<div class="eyebrow">SPACECRAFT &nbsp; / &nbsp; RECORDED TELEMETRY</div>',unsafe_allow_html=True)
    st.title('Satellite telemetry monitor')
    if a is None or b is None:
        st.info('Upload both CSVs or place segments.csv and dataset.csv beside this script.');return
    try:
        raw,df=load_data(a,b)
        for k in ['std','n_peaks','len']:
            df[k]=pd.to_numeric(df[k],errors='raise')
    except (ValueError,UnicodeError,TypeError) as e:
        st.error(str(e));return
    st.sidebar.header('Filters')
    channels=sorted(df.channel.unique())
    bounds=(df.start.min().date(),df.start.max().date())
    if st.sidebar.button('Reset filters',width='stretch'):
        for k in ['channels','dates','intervals']:st.session_state.pop(k,None)
    selected=st.sidebar.multiselect('Channels',channels,placeholder='All channels',key='channels')
    dates=st.sidebar.date_input('Segment start dates (UTC)',bounds,min_value=bounds[0],max_value=bounds[1],key='dates')
    if len(dates)!=2:
        st.info('Choose the end of the date range.');return
    start,end=[pd.Timestamp(x,tz='UTC') for x in dates]
    v=df[df.start.between(start,end+pd.Timedelta(days=1),inclusive='left')]
    if selected:v=v[v.channel.isin(selected)]
    if 'sampling' in df:
        intervals=st.sidebar.multiselect('Sampling interval',sorted(df.sampling.dropna().unique()),format_func=lambda x:f'{x} s',placeholder='All intervals',key='intervals')
        if intervals:v=v[v.sampling.isin(intervals)]
    if v.empty:
        st.info('No recorded segments match the filters. Try Reset filters.');return
    st.sidebar.caption('Complete segments are selected by their UTC start. The supplied binary anomaly flag defines the two classes.')
    st.caption(f'{v.channel.nunique()} channels   ·   {v.start.min():%d %b %Y} – {v.start.max():%d %b %Y} UTC   ·   {len(v):,} of {len(df):,} segments in view')
    for col,(k,val) in zip(st.columns(4),[('Recorded segments',f'{len(v):,}'),('Abnormal segments',f'{v.anomaly.sum():,}'),
            ('Abnormal share',f'{v.anomaly.mean():.1%}'),('Telemetry readings',f'{v.samples.sum():,}')]):
        col.metric(k,val)
    tab1,tab2=st.tabs(['Anomaly overview','Signal explorer'])
    with tab1:overview(v)
    with tab2:signals(raw,v)

if __name__=='__main__':
    main()
