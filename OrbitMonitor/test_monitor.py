"""Run with python test_monitor.py inside the extracted directory."""
from pathlib import Path
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest
from orbit import ART, load_bundle, score, predict, clean, contributions

def verify():
    ref = pd.read_csv(ART/'reference.csv',dtype={'segment':str},index_col='segment')
    pack = load_bundle()
    expected = int(ref.predicted.sum())
    at = AppTest.from_file(str(Path('app.py').resolve()),default_timeout=120).run()
    def check(n,count):
        assert not at.exception, [e.message for e in at.exception]
        assert len(at.get('plotly_chart')) == 4
        assert [m.value for m in at.metric][:2] == [f'{n:,}',f'{count:,}']
    check(len(ref),expected)
    at.slider[0].set_value(1.).run()
    check(len(ref),int((ref.score>=1).sum()))
    at.button[0].click().run()
    check(len(ref),expected)
    at.multiselect[0].set_value(['CADC0872']).run()
    group=ref[ref.channel=='CADC0872']
    check(len(group),int(group.predicted.sum()))
    at.radio[0].set_value('Upload readings').run()
    at.get('file_uploader')[0].upload('example.csv',Path('example_segment.csv').read_bytes(),'text/csv').run()
    check(1,int(ref.predicted.iloc[0]))
    print('Reference, charts, threshold, reset, channel filter and example upload passed.')
    # Preserve the exact input decimal strings when constructing a ground-truth-free upload.
    raw = pd.read_csv('segments.csv',dtype=str)
    raw = raw.loc[raw.train=='0',['segment','channel','value','timestamp','sampling']]
    at.get('file_uploader')[0].clear().run()
    at.get('file_uploader')[0].upload('test.csv',raw.to_csv(index=False).encode(),'text/csv').run()
    check(len(ref),expected)
    table,sv,cleaned = at.session_state['last_result']
    np.testing.assert_allclose(table.loc[ref.index,'score'],ref.score,atol=1e-5)
    assert (table.loc[ref.index,'top_features']==ref.top_features).all()
    assert contributions(table,pack['threshold']).alerts.sum()==expected
    assert 'anomaly' not in table
    example=pd.read_csv('example_segment.csv')
    p = predict(example.assign(anomaly=0,train=0,label='irrelevant'),pack)
    q = predict(example.iloc[::-1].assign(anomaly=1,train=1,label='ignored'),pack)
    assert p==q
    for invalid in [example.head(1),example.drop(columns='segment'),example.assign(value=np.inf),
                    example.assign(timestamp='invalid'),pd.concat([example,example])]:
        try:
            clean(invalid)
        except ValueError:
            continue
        raise AssertionError('Malformed data passed validation')
    print('All reference scores, top features, label isolation and malformed-input checks passed.')

if __name__=='__main__':
    verify()
