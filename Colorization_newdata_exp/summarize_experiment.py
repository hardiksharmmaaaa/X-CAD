from pathlib import Path
import json, html, csv
from PIL import Image,ImageOps,ImageDraw
root=Path(__file__).resolve().parent
run=root/'outputs/knife_scratch_256_seed42'
history=json.loads((run/'history.json').read_text())
metrics=json.loads((root/'outputs/knife_scratch_test/metrics.json').read_text())
best=min(history,key=lambda x:x['val']['ab_mae'])
m=metrics['per_dataset']['knife_xray']
seconds=sum(e['epoch_seconds'] for e in history)
result={'epochs_completed':len(history),'best_epoch':best['epoch'],'best_validation_ab_mae':best['val']['ab_mae'],'recorded_epoch_seconds_including_validation':seconds,'test':m,'relative_chroma_error_reduction_vs_grayscale':1-m['ab_mae']/m['grayscale_baseline_ab_mae'],'interpretation':'Same physical knife and baggage scene. Heuristically grouped held-out views, not unseen-object or independent-session performance. Scores include image background and measure scanner-color reconstruction, not material or CT color accuracy.'}
(root/'analysis/results_summary.json').write_text(json.dumps(result,indent=2))
figures=[]
sheet=Image.new('RGB',(1000,8*300),'white'); draw=ImageDraw.Draw(sheet)
for i,example in enumerate(metrics['examples']):
    path=root/'outputs/knife_scratch_test'/example['file']
    with Image.open(path) as im:
        thumb=ImageOps.contain(im.convert('RGB'),(990,260))
        sheet.paste(thumb,((1000-thumb.width)//2,i*300+28))
    title=Path(example['image']).name
    draw.text((12,i*300+8),f'{i+1}. {title}    LEFT: grayscale | CENTER: prediction | RIGHT: reference',fill='black')
    figures.append(f'<figure><figcaption>{html.escape(title)} — grayscale / prediction / reference</figcaption><img src="../outputs/knife_scratch_test/{example["file"]}" alt="Grayscale, prediction and reference comparison"></figure>')
sheet.save(root/'analysis/test_comparisons.jpg',quality=90)
body=f'''<!doctype html><html><head><meta charset="utf-8"><title>Knife U-Net: from-scratch experiment</title><style>body{{font:17px system-ui;max-width:1100px;margin:40px auto;padding:0 24px;background:#f4f5f7;color:#17202b}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:12px;text-align:left;border-bottom:1px solid #ddd}}figure{{background:white;padding:18px;margin:24px 0}}img{{display:block;max-width:100%;margin:15px auto}}p{{line-height:1.6}}.note{{padding:16px;background:#fff0d6}}</style></head><body><h1>Knife colorization: training from scratch</h1><p>Original ColorUNet, random initialization, no pretrained data or weights. 52 verified images: 36 training, 8 validation, 8 test. Input resolution 256 × 256. Checkpoint selected only by validation error.</p><table><tr><th>Measure</th><th>Result</th></tr><tr><td>Completed epochs</td><td>{len(history)}</td></tr><tr><td>Best validation epoch</td><td>{best['epoch']}</td></tr><tr><td>Validation normalized a,b MAE</td><td>{best['val']['ab_mae']:.6f}</td></tr><tr><td>Test normalized a,b MAE</td><td>{m['ab_mae']:.6f}</td></tr><tr><td>Grayscale baseline a,b MAE</td><td>{m['grayscale_baseline_ab_mae']:.6f}</td></tr><tr><td>Reduction in chroma error vs grayscale</td><td>{result['relative_chroma_error_reduction_vs_grayscale']:.1%}</td></tr><tr><td>Recorded training + validation time</td><td>{seconds/60:.2f} minutes</td></tr></table><p class="note">{result['interpretation']}</p><h2>All eight held-out test images</h2><p>Left: grayscale input. Center: model prediction. Right: original scanner color reference.</p>{''.join(figures)}</body></html>'''
(root/'analysis/results.html').write_text(body,encoding='utf-8')
report=f'''# Knife U-Net from-scratch experiment

This experiment lives inside X-CAD and imports the shared code from `../2D_colorization/colorization/` through its `run.py`. Its manifest uses relative image paths; original run provenance is preserved. Use a Python environment with PyTorch. The completed run must not be overwritten.

The knife dataset and this experiment were moved to D: because C: was full. All 52 source JPEGs were verified by SHA-256 before the C: knife folder was removed. Existing STCray data and checkpoints were left in place.

## Protocol

- One physical knife, different views; the baggage scene is shared.
- 36 training / 8 validation / 8 test images; 12 heuristic view groups, no group crosses splits.
- Repeated poses were grouped from visual review and chronological bursts. Grouping does not establish independent sessions; residual similarity across splits remains.
- Original ColorUNet unchanged, random initialization; no pretrained weights or STCray data.
- 150 epochs, 256 x 256, base channels 32, batch 8, AdamW learning rate 0.0003, weight decay 0.0001, seed 42, joint flips, CUDA AMP.
- Best checkpoint selected by validation normalized a,b MAE. Test evaluated after the planned run.

## Results

- Completed epochs: {len(history)}
- Selected epoch: {best['epoch']}
- Validation a,b MAE: {best['val']['ab_mae']:.6f}
- Test a,b MAE: {m['ab_mae']:.6f}
- Grayscale baseline a,b MAE: {m['grayscale_baseline_ab_mae']:.6f}
- Relative test color-error reduction over grayscale: {result['relative_chroma_error_reduction_vs_grayscale']:.1%}; this is not an accuracy percentage.
- Recorded training and validation time: {seconds/60:.2f} minutes; excludes startup and checkpoint writing.

{result['interpretation']}

## Files

- `outputs/knife_scratch_256_seed42/best.pt`: selected checkpoint
- `outputs/knife_scratch_256_seed42/last.pt`: final checkpoint with resume state
- `color_dataset/knife_manifest.csv`: frozen split
- `analysis/experiment_protocol.json`: grouping, settings, limitations
- `analysis/train_scratch.log`: training log
- `analysis/results.html`: all eight test comparisons
- `analysis/test_comparisons.jpg`: comparison contact sheet
- `outputs/knife_scratch_test/metrics.json`: held-out reconstruction metrics

Inference style: `knife_xray`. This checkpoint only knows the knife dataset style.
'''
(root/'README.md').write_text(report,encoding='utf-8')
print(json.dumps(result,indent=2))
