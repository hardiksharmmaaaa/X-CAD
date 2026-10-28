"""Build the offline results explorer from saved runs; does not train models.

Run: python DL_Proj/scripts/build_result_page.py
Requires Pillow. Keep result.htm inside DL_Proj alongside work*/ and result_assets/.
"""
from pathlib import Path
import collections
import hashlib
import json
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
RUNS = {'cyclegan': 'work_cyclegan', 'cut': 'work', 'sp_cut': 'work_sp_cut'}


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def relative(path):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.is_file():
        raise FileNotFoundError(p)
    return p.resolve().relative_to(ROOT).as_posix()


def main():
    records = read('work/manifests/all.json')
    metrics = read('comparison/summary.json')
    generated = {k: {r['source_id']: r for r in read(f'{d}/generated/{k}/manifest.json')}
                 for k, d in RUNS.items()}
    assets = ROOT / 'result_assets'
    assets.mkdir(exist_ok=True)
    samples = []
    for r in records:
        if r['domain'] != 'source':
            continue
        uid = r['id']
        source = relative(r['path'])
        gray = Image.open(ROOT / source).convert('L')
        mask = Image.open(ROOT / relative(r['mask_path'])).convert('L').point(lambda v: 255 if v > 127 else 0)
        # Fixed intensity-to-colour controls, not learned material estimates.
        for name, low, high in [('blue', '#d7e9ff', '#113b99'), ('amber', '#fff1c7', '#a44908')]:
            colored = ImageOps.colorize(gray, low, high)
            Image.composite(colored, Image.new('RGB', gray.size, 'white'), mask).save(assets / f'{uid}_{name}.png')
        row = {'id': uid, 'object': r['group_id'].split(':', 1)[-1], 'split': r['split'], 'source': source,
               'mask': relative(r['mask_path']), 'blue': f'result_assets/{uid}_blue.png',
               'amber': f'result_assets/{uid}_amber.png'}
        for k, d in RUNS.items():
            row[k] = relative(generated[k][uid]['path'])
            row[k + '_scene'] = relative(f'{d}/composed/images/{uid}.png')
        samples.append(row)
    targets = [{'id': r['id'], 'path': relative(r['path']), 'split': r['split']}
               for r in records if r['domain'] == 'target']
    hashes = collections.defaultdict(list)
    for r in targets:
        hashes[hashlib.sha256((ROOT / r['path']).read_bytes()).hexdigest()].append(r)
    duplicates = [[{'id': r['id'], 'split': r['split']} for r in rows]
                  for rows in hashes.values() if len({r['split'] for r in rows}) > 1]
    histories = {k: read(f'{d}/checkpoints/{k}/history.json') for k, d in RUNS.items()}
    payload = {'samples': samples, 'targets': targets, 'metrics': metrics, 'duplicates': duplicates,
               'histories': histories}
    table = ''
    detectors = ''
    for k, name in [('cyclegan', 'CycleGAN'), ('cut', 'CUT'), ('sp_cut', 'SP-CUT')]:
        m = metrics[k]; a = m['appearance']; s = m['structure']
        table += f'<tr><th>{name}</th><td>{a["fid"]:.3f}</td><td>{a["kid_mean"]:.5f}</td><td>{s["gradient_correlation"]:.4f}</td><td>{s["ssim"]:.4f}</td></tr>'
        for condition, v in m['detector'].items():
            detectors += f'<tr><th>{name} / {condition}</th><td>{v["n_train_real"]} + {v["n_train_synthetic"]}</td><td>{v["ap50"]:.3f}</td><td>{v["ap75"]:.3f}</td><td>{v["precision"]:.4f}</td><td>{v["recall"]:.3f}</td></tr>'
    page = TEMPLATE.replace('__METRICS__', table).replace('__DETECTORS__', detectors)
    page = page.replace('__DATA__', json.dumps(payload).replace('</', '<\\/'))
    (ROOT / 'result.htm').write_text(page, encoding='utf-8')
    print(f'Built {ROOT / "result.htm"}: {len(samples)} matched samples, {len(targets)} targets, {len(duplicates)} cross-split duplicate groups.')


TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Project 4 — Colorization results and progress</title>
<style>
:root{color-scheme:dark;--bg:#0b1020;--panel:#131d30;--line:#2b3952;--text:#e7edf7;--muted:#aebdd3;--accent:#75e0c2}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.6 system-ui,sans-serif}main{max-width:1400px;margin:auto;padding:36px 28px 80px}h1{font-size:clamp(30px,4vw,54px);line-height:1.12;max-width:950px;margin:16px 0}h2{font-size:27px;margin:0 0 12px}h3{font-size:18px}p{max-width:1080px}a{color:var(--accent)}.eyebrow{color:var(--accent);font-weight:700;letter-spacing:.14em;font-size:12px;text-transform:uppercase}.muted,small{color:var(--muted)}nav{display:flex;gap:20px;flex-wrap:wrap;padding:18px 0}section{margin-top:34px;padding:25px;background:var(--panel);border:1px solid var(--line);border-radius:16px;scroll-margin-top:16px}.stats,.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}.stat{border:1px solid var(--line);padding:18px;border-radius:12px}.stat b{display:block;color:var(--accent);font-size:30px}.notice{padding:16px 20px;border-left:4px solid #ffc773;background:#33291e;border-radius:6px;margin:18px 0}.controls{display:flex;flex-wrap:wrap;align-items:end;gap:14px;margin:20px 0}label{font-size:13px;color:var(--muted)}select,button{font:inherit;background:#1c2b43;border:1px solid #536682;color:var(--text);border-radius:7px;padding:10px;cursor:pointer}label select{display:block;max-width:330px}button:hover{border-color:var(--accent)}button:disabled{opacity:.4;cursor:default}figure{margin:0;background:#0e1728;border:1px solid var(--line);border-radius:10px;overflow:hidden}figure img{width:100%;aspect-ratio:1;object-fit:contain;display:block;background:#fff}figcaption{padding:12px;font-size:14px}figcaption b{display:block}.tag{font-size:11px;color:var(--accent);text-transform:uppercase;letter-spacing:.07em}.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:12px;border-bottom:1px solid var(--line)}th{color:var(--accent)}.two{display:grid;grid-template-columns:1fr 1fr;gap:24px}.checklist li{margin:12px 0}.gallery{display:grid;grid-template-columns:repeat(6,1fr);gap:10px}.gallery img{width:100%;aspect-ratio:1;object-fit:contain;background:#fff}.gallery small{display:block;overflow-wrap:anywhere}details{border-top:1px solid var(--line);padding:14px 0}summary{cursor:pointer;font-weight:650}code{font-size:13px;color:#d4c1ff;overflow-wrap:anywhere}.wide-image{max-width:100%;background:#fff}.status{display:inline-block;padding:3px 9px;background:#243c3b;border-radius:20px;color:var(--accent);font-size:12px}.warning{background:#473723;color:#ffd391}svg{width:100%;height:200px}noscript{display:block;padding:20px;background:#473723}footer{margin-top:24px;color:var(--muted);font-size:13px}
@media(max-width:900px){.grid,.stats{grid-template-columns:repeat(2,minmax(0,1fr))}.two{grid-template-columns:1fr}.gallery{grid-template-columns:repeat(3,1fr)}}@media(max-width:520px){main{padding:20px 12px}section{padding:16px}.grid{grid-template-columns:1fr}.gallery{grid-template-columns:repeat(2,1fr)}}
</style></head><body><main>
<div class="eyebrow">ECCE 735 · Project 4 · Evidence review · 19 October 2026</div>
<h1>CT projections → pseudo-colored X-rays</h1>
<p class="muted">A working end-to-end prototype with three completed model runs. The required benchmark validation is still unfinished. Explore the actual saved outputs below; colors represent synthesized scanner appearance, not recovered material composition.</p>
<nav><a href="#explore">Compare images</a><a href="#scores">Results</a><a href="#progress">Project progress</a><a href="#audit">Audit findings</a><a href="#methods">Other techniques</a><a href="#next">Next steps</a></nav>
<div class="stats"><div class="stat"><b>336</b>projections · 14 CT objects</div><div class="stat"><b>105</b>local real X-ray crops</div><div class="stat"><b>3 × 60</b>models × training epochs</div><div class="stat"><b>15</b>real test images · one class</div></div>
<section id="explore"><div class="eyebrow">Actual saved model outputs</div><h2>Compare the same projection</h2>
<p>“GAN” here is CycleGAN. CUT and SP-CUT also use an adversarial discriminator. These are matched outputs for the same source ID, without retouching. Start with held-out test objects; the filters also expose training and validation samples.</p>
<div class="controls"><label>Split<select id="split"><option value="test">Test only</option><option value="val">Validation only</option><option value="train">Training only</option><option value="all">All splits</option></select></label><label>CT object<select id="object"></select></label><label>Projection<select id="sample"></select></label><button id="prev" type="button">← Previous</button><button id="nextSample" type="button">Next →</button></div>
<p id="sampleInfo" aria-live="polite" class="muted"></p><div id="comparison" class="grid"></div>
<details><summary>Show mask and classical colorization controls</summary><p>New deterministic demonstrations: blue and amber lookup tables map grayscale intensity to a fixed palette, using the source mask and a white background. No training, target matching, material prediction or benchmark scores are claimed.</p><div id="classical" class="grid"></div></details>
<details><summary>Show synthetic scene composition for this projection</summary><p>Existing outputs on procedural backgrounds with alpha blending. These are not real benign baggage scans or a physical transmission simulation.</p><div id="scenes" class="grid"></div></details>
<noscript>Enable JavaScript for sample selection. Static results and progress remain below. <a href="docs/figures/model_comparison.png">Open the existing comparison figure.</a></noscript>
</section>
<section><h2>Real target appearance</h2><p>Examples from the local target test split. They are <strong>unpaired references</strong>, not ground-truth colors for the selected CT projection.</p><div class="gallery" id="targets"></div></section>
<section id="scores"><div class="eyebrow">Saved comparison/summary.json</div><h2>What the current numbers say</h2><div class="table-wrap"><table><thead><tr><th>Method</th><th>FID ↓</th><th>KID ↓</th><th>Gradient correlation ↑</th><th>SSIM ↑</th></tr></thead><tbody>__METRICS__</tbody></table></div>
<p>SP-CUT has the lowest recorded FID; CUT has the lowest KID; CycleGAN has the strongest gradient correlation. SP-CUT improves gradient correlation over CUT from 0.1925 to 0.4018. These are exploratory observations, not a statistically established winner.</p>
<div class="notice">Only 48 generated test views from two CT objects are compared with 15 real crops. FID uses a custom implementation and small covariance samples; rankings may be unstable. Near-zero or negative SSIM and visible halos, striping and shape changes show substantial remaining quality problems. Source padding is black, target padding is white; full-image metrics include this mismatch.</div>
<h3>Downstream detector study</h3><div class="table-wrap"><table><thead><tr><th>Run / condition</th><th>Real + synthetic training</th><th>AP50</th><th>AP75</th><th>Precision</th><th>Recall</th></tr></thead><tbody>__DETECTORS__</tbody></table></div>
<p>D_000 uses only real crops; D_050 adds 37 synthetic examples to 74 real training examples. All conditions reach AP50/AP75 = 1.0. Precision improves for CUT and CycleGAN but drops for SP-CUT. The evidence does <strong>not establish improved real baggage detection</strong>.</p><p class="muted">The code's “mAP” averages the configured IoU thresholds 0.50 and 0.75; it is not standard COCO AP@[.50:.95]. The detector sees one foreground class on isolated real crops. Real-only results vary across runs, and the detector entry point does not reset the training seed for matched conditions.</p>
<details><summary>Training history and provenance</summary><p>Each saved history contains 60 epochs and 14,400 steps. Selection uses validation gradient correlation minus 0.05 × Lab mean difference. The charts show that composite selection score, not test accuracy. One configured seed (42), one local target domain.</p><div id="histories" class="grid"></div><p><a href="comparison/summary.json">Raw metrics</a> · <a href="REPORT.md">Existing report</a> · <a href="configs/default.yaml">Configuration</a></p></details></section>
<section id="progress"><div class="eyebrow">Assignment requirements checked against artifacts</div><h2>What you have completed</h2><div class="table-wrap"><table><thead><tr><th>Requirement</th><th>Evidence in DL_Proj</th><th>Status</th></tr></thead><tbody>
<tr><th>CT projection and masks</th><td>3D TIFF / VOL loading, resampling, 24 yaw views per object, 256² crops, threshold-derived masks; 336 images. Source splits: 240 / 48 / 48, grouped by object.</td><td><span class="status">Implemented + run</span></td></tr>
<tr><th>Real target preparation</th><td>105 local knife/wrench X-rays; supplied masks preferred, background extraction fallback; train/val/test = 74 / 16 / 15.</td><td><span class="status warning">Substitute data</span></td></tr>
<tr><th>At least two unpaired methods</th><td>CycleGAN and CUT implemented; ResNet-9 generators and PatchGAN. Third condition: SP-CUT structure penalty. Best/last checkpoints, histories and 336 outputs per method exist.</td><td><span class="status">Completed locally</span></td></tr>
<tr><th>Meaningful ablation</th><td>CUT vs SP-CUT with λ_structure = 1.0. Actual implementation is unmasked in this training pipeline; fix before claiming mask-aware preservation.</td><td><span class="status warning">Preliminary</span></td></tr>
<tr><th>Independent STCRay and PIDray experiments</th><td>Required by the course document. Neither benchmark was used in the saved runs; config placeholders alone do not implement dataset adapters.</td><td><span class="status warning">Not completed</span></td></tr>
<tr><th>Appearance evaluation</th><td>FID/KID, Lab/HSV distributions, source/output gradient correlation and SSIM, qualitative figures. Bootstrap utilities exist but final reports do not include their confidence intervals.</td><td><span class="status warning">Pilot complete</span></td></tr>
<tr><th>Detector augmentation study</th><td>Faster R-CNN real-only vs real + synthetic, procedural scene generation, annotations and result JSONs. Required real benchmark evaluation is outstanding.</td><td><span class="status warning">Pilot complete</span></td></tr>
<tr><th>Submission package</th><td>Code, tests, configs, environment lock, report and figures exist. Course asks for an 8-page IEEE-format report, presentations and demo video; those final artifacts were not found here.</td><td><span class="status warning">Partial</span></td></tr>
</tbody></table></div><p><strong>Overall:</strong> the engineering prototype and local experiments are substantially complete. Scientific validation and the full course submission are not complete; a numerical completion percentage would hide the missing benchmark work.</p>
<p class="muted">The course document lists 25 November as the all-deliverables deadline (37 days after this review). Three seeds are your project plan's robustness target, rather than an explicit count in the Project 4 assignment text.</p>
</section>
<section id="audit"><div class="eyebrow">Code and data findings</div><h2>Corrections needed before final claims</h2>
<details open><summary>1. Confirmed duplicate across train and validation</summary><p>The processed images <code>tgt_20261006_104428_394_1_Copy</code> (train) and <code>tgt_20261006_104428_394_1</code> (validation) have identical SHA-256 hashes. The target builder groups by two acquisition dates, then falls back to random splitting. Deduplicate and group by physical object/acquisition before rerunning. This exact-hash audit found no identical target test image crossing splits; near-duplicates and repeated physical objects still need checking.</p></details>
<details open><summary>2. SP-CUT is not mask-aware in the saved pipeline</summary><p><code>data/dataset.py</code> and <code>unpaired_collate</code> emit A, B and IDs, but no A_mask. Consequently <code>models/cut.py</code> takes the unmasked structure-loss branch. In <code>models/losses.py</code>, source is in [-1,1] and generated luminance is in [0,1], creating a gradient scale mismatch. The loss uses finite differences, not the documented Sobel + low-frequency combination. Pass and augment masks, align ranges, and rerun the ablation.</p></details>
<details><summary>3. CycleGAN and CUT differ from some descriptions</summary><p>CycleGAN disables identity loss for the configured 1-channel input / 3-channel output, despite its nonzero YAML weight. CUT adds a learned RGB-to-gray re-embedding layer. Its NCE branch uses source queries, generated positives/negatives and no explicit matching-positive exclusion in negative sampling. Document these adaptations and compare against the reference implementation before calling this a faithful reproduction.</p></details>
<details><summary>4. Metrics and controlled detector comparisons need work</summary><p>The FID covariance fallback symmetrizes the covariance product before eigen decomposition; this is not generally equivalent to the required matrix square root. Validate against a standard implementation. Feature loading can fall back to random weights, but reports do not record which weights actually loaded. Detector heads are freshly initialized without a per-condition seed reset; the training script evaluates the final model without reloading best.pt. Bootstrap functions are not wired into the saved evaluation reports.</p></details>
<details><summary>5. Data realism, reproducibility and artifacts</summary><p>Views cover a yaw orbit rather than arbitrary 3D orientations; CT masks are threshold estimates. Black source vs white target padding offers a shortcut to the model. Synthetic backgrounds and alpha blending do not model X-ray overlap physics. Absolute Windows data paths reduce portability. Translation checkpoints omit optimizer/scheduler/RNG state, and the comparison runner skips a training stage when best.pt exists even if training was interrupted. Archive resolved configs, hashes and completion markers.</p></details>
<details><summary>6. Test status in this review</summary><p>The existing documentation records 76 passing tests. A fresh attempt with the currently available Python 3.10.13 failed before collection because pytest is missing. The documented training environment is a different Python installation. The old pass count is not presented here as a fresh verification.</p></details>
</section>
<section id="methods"><div class="eyebrow">Candidates, not invented results</div><h2>Other techniques we can evaluate</h2><div class="table-wrap"><table><thead><tr><th>Technique</th><th>Fit for this project</th><th>Current evidence</th></tr></thead><tbody>
<tr><th>Fixed palette lookup tables</th><td>Cheap no-learning controls for appearance vs preserved geometry. Colors cannot identify materials from grayscale alone.</td><td>Blue / amber demos available above for every source.</td></tr>
<tr><th>U-Net generator in an unpaired objective</th><td>Swap the ResNet generator in CUT or CycleGAN for U-Net; compare identical splits and training budgets. A practical architecture ablation.</td><td>Proposed; no comparable DL_Proj run.</td></tr>
<tr><th>FastCUT</th><td>Reference CUT variant for a speed/quality trade-off; record runtime and verify its exact loss settings.</td><td>Proposed. <a href="https://github.com/taesungp/contrastive-unpaired-translation">Authors' implementation</a></td></tr>
<tr><th>Pix2pix / supervised U-Net</th><td>Requires aligned input/output pairs. Converting real RGB X-rays to grayscale creates a proxy task, not paired CT-to-scanner ground truth. Evaluate domain transfer separately.</td><td>Proposed. <a href="https://phillipi.github.io/pix2pix/">Pix2pix reference</a></td></tr>
<tr><th>Conditional diffusion</th><td>Palette demonstrates image-to-image colorization. Adapting to unpaired CT requires an explicit training strategy and structure conditioning; larger data/compute needs make it a later experiment.</td><td>Proposed. <a href="https://arxiv.org/abs/2111.05826">Palette paper</a></td></tr>
</tbody></table></div><p>Recommended order: correct and validate the existing CUT/SP-CUT experiment, add a U-Net ablation, then consider more expensive models. Separate scanner domains and reliable evaluation are more valuable now than adding a fourth model without a clean comparison.</p></section>
<section id="next"><h2>Next work, in priority order</h2><ol class="checklist"><li><strong>Freeze clean data:</strong> remove duplicates, use object/acquisition splits, obtain and prepare STCRay/PIDray separately, audit masks and padding.</li><li><strong>Correct experimental code:</strong> pass masks through augmentation/collation, normalize structure losses consistently, validate FID/AP, fix detector seed/checkpoint handling and save weight provenance.</li><li><strong>Run the required comparison:</strong> CycleGAN and CUT on both benchmark domains with matched budgets; rerun SP-CUT as the ablation. Use the planned three seeds and report uncertainty.</li><li><strong>Test downstream utility:</strong> real-only vs supplemented detectors on untouched full real scenes, standard AP@[.50:.95], precision/recall and failure cases. Use paired resampling at the object/scene level.</li><li><strong>Finish delivery:</strong> 8-page IEEE report, reproducible environment and inference command, checkpoint archive, presentation and demonstration video.</li></ol></section>
<footer>Evidence: course assignment DOCX; src/project4; configs; work*/manifests, checkpoints, generated and detections; comparison/summary.json; REPORT.md. This page shows existing trained outputs and newly computed palette controls. No model was retrained. Keep result.htm with work/, work_cyclegan/, work_sp_cut/ and result_assets/. Rebuild using <code>python scripts/build_result_page.py</code> from DL_Proj.</footer>
</main><script id="data" type="application/json">__DATA__</script><script>
'use strict';
const D=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id);
const names={source:'Grayscale CT projection',cyclegan:'CycleGAN',cut:'CUT',sp_cut:'SP-CUT',mask:'Source support mask',blue:'Blue LUT control',amber:'Amber LUT control'};
let filtered=[];
function option(value,text){const e=document.createElement('option');e.value=value;e.textContent=text;return e;}
function splitRows(){return D.samples.filter(r=>$('split').value==='all'||r.split===$('split').value);}
function objects(){const sel=$('object');sel.replaceChildren(option('all','All objects'));[...new Set(splitRows().map(r=>r.object))].sort().forEach(x=>sel.append(option(x,x)));samples();}
function samples(){filtered=splitRows().filter(r=>$('object').value==='all'||r.object===$('object').value);$('sample').replaceChildren(...filtered.map((r,i)=>option(String(i),r.id)));render();}
function card(path,title,kind){const fig=document.createElement('figure'),a=document.createElement('a'),img=document.createElement('img'),cap=document.createElement('figcaption'),b=document.createElement('b'),tag=document.createElement('span');a.href=path;a.target='_blank';a.rel='noopener';img.src=path;img.alt=title;img.loading='lazy';img.addEventListener('error',()=>{img.alt='Image unavailable: '+path;cap.append(document.createTextNode(' — missing local file'));});a.append(img);b.textContent=title;tag.className='tag';tag.textContent=kind;cap.append(b,tag);fig.append(a,cap);return fig;}
function render(){const index=Number($('sample').value),r=filtered[index];if(!r)return;$('sampleInfo').textContent=`${r.id} · ${r.object} · ${r.split} split · ${index+1} of ${filtered.length} matching views. Click an image to open full size.`;$('comparison').replaceChildren(...['source','cyclegan','cut','sp_cut'].map(k=>card(r[k],names[k],k==='source'?'Input':'Saved trained output')));$('classical').replaceChildren(...['mask','blue','amber'].map(k=>card(r[k],names[k],k==='mask'?'Projection support':'Deterministic control · not learned')));$('scenes').replaceChildren(...['cyclegan','cut','sp_cut'].map(k=>card(r[k+'_scene'],names[k]+' composition','Saved synthetic scene')));$('prev').disabled=index===0;$('nextSample').disabled=index===filtered.length-1;}
$('split').addEventListener('change',objects);$('object').addEventListener('change',samples);$('sample').addEventListener('change',render);
for(const [id,delta] of [['prev',-1],['nextSample',1]])$(id).addEventListener('click',()=>{$('sample').selectedIndex+=delta;render();});
D.targets.filter(r=>r.split==='test').slice(0,12).forEach(r=>{const c=card(r.path,r.id,'Unpaired real test reference');$('targets').append(c);});
for(const [k,v]of Object.entries(D.histories)){const h=v.history.filter(x=>x.val),vals=h.map(x=>x.val.score),lo=Math.min(...vals),hi=Math.max(...vals),points=h.map((x,i)=>`${10+i*280/Math.max(1,h.length-1)},${170-(x.val.score-lo)*140/Math.max(.001,hi-lo)}`).join(' ');const box=document.createElement('div');box.innerHTML=`<h3>${names[k]}</h3><svg viewBox="0 0 300 200" role="img" aria-label="${names[k]} validation selection score over training"><line x1="10" x2="290" y1="170" y2="170" stroke="#536682"/><polyline points="${points}" fill="none" stroke="#75e0c2" stroke-width="3"/><text x="10" y="195" fill="#aebdd3" font-size="12">Epoch 1 → 60 · own vertical scale</text></svg><small>Range ${lo.toFixed(3)} to ${hi.toFixed(3)} · best ${v.best_score.toFixed(3)}</small>`;$('histories').append(box);}
objects();
</script></body></html>'''

if __name__ == '__main__':
    main()
