import json
import os
from pathlib import Path
from datetime import datetime, timezone
from copy import deepcopy

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'experiments' / 'outputs'
DEST = ROOT / 'backend/assets_v2/reports/model_report.json'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

old = read(DEST)
assert old['version'] in ('2.0', '2.0.0'), 'Expected original report; stop if already updated.'
test = read(OUT / 'optimized_final_test/optimized_test_report.json')
rel = read(OUT / 'optimized_reliability/reliability_comparison.json')
assert test['random_forest_trees'] == 75 and test['calibrated'] is False
assert test['test_records'] == old['dataset']['clean_test_records'] == 133437
assert test['incorrect_predictions'] == 354
rows = [r for r in rel if r['model'] == 'Optimized Ensemble (75 trees)']
assert {str(r['evidence_level']) for r in rows} == {'3','5','7','10','all'}
val = next(r for r in rows if r['evidence_level'] == 'all')
report = deepcopy(old)
report['version'] = '2.1.0'
report['generated_at'] = datetime.now(timezone.utc).isoformat()
report['primary_model'].update(random_forest_trees=75, selection_basis='Validation performance and local memory usage', optimized=True)
p = report['performance']
for key in ('macro_precision','macro_recall','macro_f1','weighted_f1','top3_accuracy','top5_accuracy','correct_predictions','incorrect_predictions','log_loss','brier_score','ece','high_confidence_errors'):
    p[key] = test[key]
p.update(validation_accuracy=val['raw_accuracy'], clean_test_accuracy=test['accuracy'], official_test_accuracy=None, calibrated=False, ece_bins=15)
report['historical_research'] = {k: deepcopy(old[k]) for k in ('performance','calibration','model_comparison','robustness_results','weakest_diseases')}
report['historical_research']['model_version'] = '2.0.0'
report['historical_research']['random_forest_trees'] = 200
report['calibration'].update(historical_only=True, model_version='2.0.0', enabled=False, deployment_ready=False)
report['robustness_scope'] = 'Historical V2.0 benchmark; 200-tree ensemble, 20,000 synthetic test records, percentage masking.'
for r in report['robustness_results']:
    r['historical_only'] = True
    r['model_version'] = '2.0.0'
    if r['model'] == 'Five-Model Ensemble':
        r['model'] = 'Five-Model Ensemble (200 trees, historical)'
# Preserve unchanged benchmark models; replace only changed models.
for r in report['model_comparison']:
    if r['model'] == 'Five-Model Ensemble':
        for k in ('macro_precision','macro_recall','macro_f1','weighted_f1','top3_accuracy','top5_accuracy','log_loss','incorrect_predictions'):
            r[k] = test[k]
        r.update(accuracy=test['accuracy'], random_forest_trees=75, model_version='2.1.0')
    elif r['model'] == 'Random Forest':
        c = next(c for c in test['component_results'] if c['model'] == 'Random Forest')
        for k in ('accuracy','macro_f1','log_loss','incorrect_predictions'):
            r[k] = c[k]
        for k in ('macro_precision','macro_recall','weighted_f1','top3_accuracy','top5_accuracy'):
            r[k] = None
        r.update(random_forest_trees=75, model_version='2.1.0')
    else:
        r['benchmark_source'] = 'Unchanged model, original clean test benchmark'
report['model_comparison'].sort(key=lambda r: r['accuracy'], reverse=True)
report['weakest_diseases'] = test['weakest_diseases']
report['optimized_reliability'] = {'model_version':'2.1.0','validation_records':19887,'scope':'Synthetic validation evidence-count masking; not a clinical evaluation','thresholds_validated':False,'results':rows}
report['uncertainty'] = test['uncertainty']
report['optimization'] = dict(original_random_forest_trees=200, random_forest_trees=75, original_rf_size_mib=18.04, optimized_rf_size_mib=6.74, rf_size_reduction_percent=62.63, original_peak_ram_mib=702.20, optimized_peak_ram_mib=373.59, optimized_working_set_mib=294.01, peak_ram_reduction_percent=round((1-373.59/702.20)*100,2), memory_scope='Local Windows process measurements; Render not verified')
report['limitations'] += ['Optimized ensemble evaluated on previously used clean comparative test data, not the unfiltered official test set.', 'Historical calibration and percentage-masking results apply to V2.0, not the optimized ensemble.', 'Calibration disabled; uncertainty thresholds are not clinically validated.', 'Local Windows memory measurements do not establish Linux deployment memory usage.']
assert len(report['supported_diseases']) == 49
assert p['correct_predictions'] + p['incorrect_predictions'] == 133437
backup = OUT / 'production_backup' / 'model_report_before_v2_1.json'
backup.parent.mkdir(parents=True, exist_ok=True)
if not backup.exists():
    backup.write_bytes(DEST.read_bytes())
tmp = DEST.with_suffix('.json.tmp')
tmp.write_text(json.dumps(report, indent=4, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
assert read(tmp)['version'] == '2.1.0'
os.replace(tmp, DEST)
print('PERFORMANCE REPORT UPDATE COMPLETED')
print('Version:', report['version'])
print('Validation accuracy:', f"{p['validation_accuracy']:.4%}")
print('Clean test accuracy:', f"{p['clean_test_accuracy']:.4%}")
print('Official unfiltered test accuracy: N/A')
print('Historical calibration and robustness: preserved and labelled')
print('Optimized reliability levels:', len(rows))
print('Supported diseases:', len(report['supported_diseases']))
print('Report:', DEST)
print('Backup:', backup)
