"""Summarize fresh results and explicitly referenced K0/D2 results separately."""
import csv
import json
import statistics
from run_queue import complete
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def main():
    specs=json.loads((ROOT/'experiments.json').read_text())
    fold_rows=[];agg=[]
    for name,spec in specs.items():
        for ds in ('BUSI','DDTI','UDIAT','TN3K'):
            rows=[]
            for i in range(5):
                out=ROOT/name/'result'/ds/('fold%d'%i)
                ref=out/'reuse_manifest.json'
                if ref.exists():
                    source=Path(json.loads(ref.read_text())['summary']);reused=True
                else:
                    matches=list((out/'results').glob('*/summary.json'))
                    if len(matches)>1:raise RuntimeError('Ambiguous summaries: '+str(out))
                    source=matches[0] if matches else None;reused=False
                if source is None or not source.exists():continue
                source_fold=source.parent.parent.parent
                if not complete(source_fold,spec['expected_id']):
                    raise RuntimeError('Invalid result identity/checkpoint/test IDs: '+str(source_fold))
                x=json.loads(source.read_text())
                row={'sandbox':name,'dataset':ds,'fold':i,'reused':reused,
                    'dice':x['dice'],'iou':x['iou'],'hd95_finite_mean':x['hd95_finite_mean'],
                    'empty_prediction_count':x['empty_prediction_count'],
                    'hd95_inf_count':x['hd95_inf_count'],'n':x['n'],
                    'summary_path':str(source),'checkpoint_sha256':x['checkpoint_sha256']}
                rows.append(row);fold_rows.append(row)
            result={'sandbox':name,'dataset':ds,'completed_folds':len(rows),
                    'status':'complete' if len(rows)==5 else 'incomplete'}
            # Never present a partial-fold average as a final result.
            if len(rows)==5:
                for field in ('dice','iou','hd95_finite_mean'):
                    vals=[r[field] for r in rows]
                    result[field+'_mean']=statistics.mean(vals)
                    result[field+'_sample_std']=statistics.stdev(vals)
                result['empty_prediction_count_sum']=sum(r['empty_prediction_count'] for r in rows)
                result['hd95_inf_count_sum']=sum(r['hd95_inf_count'] for r in rows)
            agg.append(result)
    for filename,rows in [('fold_results.csv',fold_rows),('replacement_summary.csv',agg)]:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        with (ROOT/filename).open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    (ROOT/'replacement_summary.json').write_text(json.dumps(agg,ensure_ascii=False,indent=2))
    print('Complete model-dataset rows:',sum(r['status']=='complete' for r in agg),'/',len(agg))
    print('fold_results.csv; replacement_summary.csv; replacement_summary.json')

if __name__=='__main__':main()

