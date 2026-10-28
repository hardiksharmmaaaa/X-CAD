import { useEffect, useRef, useState } from 'react';
import { ArrowDownToLine, ArrowRight, ArrowUpRight, Box, Check, ChevronDown, CircleHelp, Download, ImagePlus, Layers3, Loader2, Maximize, Minus, Move, Plus, Redo2, RotateCcw, ScanLine, Scissors, Settings2, ShieldCheck, Sparkles, Undo2, Upload, X } from 'lucide-react';
import { type Asset, type Mask, type Settings, type Job, type Placement, request, post, waitJob, url } from './api';
import EditorCanvas from './Canvas';
import MaskEditor from './MaskEditor';
import ColorizationPreview from './ColorizationPreview';

const initial: Settings = { transform: { x: 0, y: 0, scale: 1, rotation: 0 }, mode: 'xray', strength: 1, softness: 1 };

function UploadCard({ role, asset, busy, onUpload, disabled }: { role: 'threat' | 'baggage'; asset?: Asset; busy: boolean; onUpload: (file: File) => void; disabled?: boolean }) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  return <div className={`upload-card ${asset ? 'has-image' : ''} ${over ? 'drag-over' : ''} ${disabled ? 'locked' : ''}`} onDragOver={e => { e.preventDefault(); if (!disabled) setOver(true); }} onDragLeave={() => setOver(false)} onDrop={e => { e.preventDefault(); setOver(false); if (!disabled && !busy && e.dataTransfer.files[0]) onUpload(e.dataTransfer.files[0]); }}>
    <input ref={input} aria-label={`Upload ${role} image`} type="file" accept="image/png,image/jpeg" disabled={disabled || busy} onChange={e => { if (e.target.files?.[0]) onUpload(e.target.files[0]); e.target.value = ''; }} />
    {asset ? <><div className="source-image"><img src={url(asset.id)} alt={`Uploaded ${role}: ${asset.name}`} /><button className="replace" disabled={busy} onClick={() => input.current?.click()} aria-label={`Replace ${role} image`}><Upload size={13} /> Replace</button></div><div className="source-details"><span title={asset.name}>{asset.name}</span><small>{asset.width} × {asset.height} px</small></div></> : <button className="drop-content" disabled={disabled || busy} onClick={() => input.current?.click()}>
      <span className="upload-icon">{busy ? <Loader2 className="spin" size={22} /> : role === 'threat' ? <ImagePlus size={22} strokeWidth={1.5} /> : <Box size={22} strokeWidth={1.5} />}</span>
      <strong>{busy ? 'Uploading image…' : role === 'threat' ? 'Upload your threat item' : 'Upload your baggage'}</strong><span>{disabled ? 'Add a threat item to continue' : 'Drop an image here or browse files'}</span><small>PNG, JPG · up to 20 MB</small>
    </button>}
  </div>;
}

function NumberField({ label, value, onChange, min, max, suffix, step = 1 }: { label: string; value: number; onChange: (n: number) => void; min: number; max: number; suffix?: string; step?: number }) {
  return <label className="number-field"><span>{label}</span><div><input type="number" aria-label={label} value={Number(value.toFixed(2))} min={min} max={max} step={step} onChange={e => { const n = e.target.valueAsNumber; if (Number.isFinite(n)) onChange(Math.min(max, Math.max(min, n))); }} /><small>{suffix}</small></div></label>;
}

export default function App() {
  const [health, setHealth] = useState<{ ready: boolean }>();
  const [threat, setThreat] = useState<Asset>();
  const [baggage, setBaggage] = useState<Asset>();
  const [color, setColor] = useState<Asset>();
  const [mask, setMask] = useState<Mask>();
  const [maskAccepted, setMaskAccepted] = useState(false);
  const [settings, setSettings] = useState<Settings>(initial);
  const [artifact, setArtifact] = useState<Asset>();
  const [uploading, setUploading] = useState('');
  const [colorStatus, setColorStatus] = useState('');
  const [renderStatus, setRenderStatus] = useState('');
  const [error, setError] = useState('');
  const [maskBusy, setMaskBusy] = useState(false);
  const [maskOpen, setMaskOpen] = useState(false);
  const [view, setView] = useState('colorization');
  const [zoom, setZoom] = useState(1);
  const [compare, setCompare] = useState(50);
  const [help, setHelp] = useState(false);
  const [history, setHistory] = useState<Settings[]>([]);
  const [future, setFuture] = useState<Settings[]>([]);
  const revision = useRef(0);
  const generation = useRef(0);
  const settingsRef = useRef(settings); settingsRef.current = settings;
  const bagRef = useRef(baggage); bagRef.current = baggage;
  const maskRef = useRef(mask); maskRef.current = mask;

  useEffect(() => {
    const check = () => request<{ ready: boolean }>('/health').then(setHealth).catch(() => setHealth({ ready: false }));
    check(); const timer = setInterval(check, 15000); return () => clearInterval(timer);
  }, []);

  const invalidate = () => { revision.current++; setArtifact(undefined); setRenderStatus(''); setView(v => v === 'colorization' ? v : 'edit'); };
  const commit = (next: Settings) => { setHistory(h => [...h.slice(-39), settingsRef.current]); setFuture([]); setSettings(next); invalidate(); };
  const undo = () => { if (!history.length) return; setFuture(f => [settingsRef.current, ...f]); setSettings(history[history.length - 1]); setHistory(h => h.slice(0, -1)); invalidate(); };
  const redo = () => { if (!future.length) return; setHistory(h => [...h, settingsRef.current]); setSettings(future[0]); setFuture(f => f.slice(1)); invalidate(); };
  const place = (transform: Placement) => commit({ ...settingsRef.current, transform });
  const defaultPlacement = (bag?: Asset, m?: Mask): Placement => {
    if (!bag || !m) return initial.transform;
    const [x0, y0, x1, y1] = m.bounds;
    return { x: bag.width / 2, y: bag.height / 2, rotation: 0, scale: Math.min(bag.width * .32 / (x1 - x0), bag.height * .55 / (y1 - y0), 2) };
  };
  const resetPlacement = (bag = baggage, m = mask) => { setSettings(s => ({ ...s, transform: defaultPlacement(bag, m) })); setHistory([]); setFuture([]); invalidate(); };

  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (maskOpen || !baggage || !color || (e.target as HTMLElement).matches('input,select,textarea')) return;
      if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) {
        e.preventDefault(); const p = settingsRef.current.transform; const n = e.shiftKey ? 10 : 1;
        place({ ...p, x: Math.max(0, Math.min(baggage.width, p.x + (e.key === 'ArrowLeft' ? -n : e.key === 'ArrowRight' ? n : 0))), y: Math.max(0, Math.min(baggage.height, p.y + (e.key === 'ArrowUp' ? -n : e.key === 'ArrowDown' ? n : 0))) });
      }
    };
    window.addEventListener('keydown', handler); return () => window.removeEventListener('keydown', handler);
  }, [maskOpen, baggage, color]);

  const runColorization = async (asset: Asset, selectedMask: Mask, token: number) => {
    setColorStatus('queued');
    setError(''); setColor(undefined); invalidate(); setView('colorization');
    try {
      const job = await post<Job>('/colorizations', { asset_id: asset.id, mask_id: selectedMask.id });
      const result = await waitJob(job, state => { if (generation.current === token) setColorStatus(state); });
      if (generation.current === token) { setColor(result); setColorStatus(''); setView('colorization'); }
    } catch (e) { if (generation.current === token) { setError((e as Error).message); setColorStatus('failed'); } }
  };
  const upload = async (role: 'threat' | 'baggage', file: File) => {
    if (file.size > 20 * 1024 * 1024) { setError('Choose a PNG or JPEG up to 20 MB.'); return; }
    setUploading(role); setError('');
    try {
      const form = new FormData(); form.append('role', role); form.append('file', file);
      const result = await request<Asset>('/assets', { method: 'POST', body: form });
      if (role === 'threat') {
        ++generation.current; setThreat(result); setColor(undefined); setColorStatus(''); setMask(result.mask); setMaskAccepted(false);
        resetPlacement(bagRef.current, result.mask); setView('colorization');
      } else { setBaggage(result); resetPlacement(result, maskRef.current); }
    } catch (e) { setError((e as Error).message); } finally { setUploading(''); }
  };
  const autoMask = async (method: string) => {
    if (!threat) return;
    const token = generation.current; setMaskBusy(true); setError('');
    try {
      const form = new FormData(); form.append('source_id', threat.id); form.append('method', method);
      const result = await request<Mask>('/masks', { method: 'POST', body: form });
      if (token === generation.current) { ++generation.current; setColor(undefined); setColorStatus(''); setMask(result); setMaskAccepted(false); resetPlacement(bagRef.current, result); setView('colorization'); }
    } catch (e) { setError((e as Error).message); } finally { setMaskBusy(false); }
  };
  const render = async () => {
    if (!color || !mask || !baggage) return;
    const current = revision.current;
    setError(''); setRenderStatus('queued');
    try {
      const job = await post<Job>('/renders', { color_id: color.id, baggage_id: baggage.id, mask_id: mask.id, ...settingsRef.current, revision: current });
      const result = await waitJob(job, state => { if (revision.current === current) setRenderStatus(state); });
      if (revision.current === current) { setArtifact(result); setView('composite'); setRenderStatus(''); }
    } catch (e) { if (revision.current === current) { setError((e as Error).message); setRenderStatus(''); } }
  };

  const ready = Boolean(color && baggage && mask);
  const step = artifact ? 4 : ready ? 3 : threat ? 2 : 1;
  const p = settings.transform;
  const bounds = mask?.bounds ?? [0, 0, 1, 1];
  const objectWidth = bounds[2] - bounds[0], objectHeight = bounds[3] - bounds[1];
  const rad = p.rotation * Math.PI / 180;
  const extentX = (Math.abs(Math.cos(rad)) * objectWidth + Math.abs(Math.sin(rad)) * objectHeight) * p.scale / 2;
  const extentY = (Math.abs(Math.sin(rad)) * objectWidth + Math.abs(Math.cos(rad)) * objectHeight) * p.scale / 2;
  const fits = Boolean(baggage && p.x >= extentX && p.y >= extentY && p.x + extentX <= baggage.width && p.y + extentY <= baggage.height);
  return <div className="studio">
    <aside className="nav-rail"><a className="brand-symbol" href="/" aria-label="Baggage Studio home"><ScanLine size={25} strokeWidth={1.5} /></a><div className="rail-rule" /><span className="rail-active" title="Compose"><Layers3 size={20} /></span><button className="rail-help" aria-label="About this workspace" onClick={() => setHelp(true)}><CircleHelp size={20} /></button><span className="rail-tag">XC</span></aside>
    <div className="studio-body">
      <header className="topbar"><div className="wordmark">Baggage<span>Studio</span><span className="beta">LAB</span></div><span className="header-divider" /><div className="project-name">Untitled composition <ChevronDown size={13} /></div><div className="header-right"><span className="local-pill"><span /> Local workspace</span><button className="primary export-top" disabled={!artifact || !maskAccepted} onClick={() => artifact && window.location.assign(url(artifact.id, 'image.png'))}><ArrowDownToLine size={16} /> Export image</button></div></header>
      <div className="intro-row"><div><div className="eyebrow">X-CAD / REGION COLORIZATION</div><h1>Test your threat colorization.</h1></div><div className="model-status"><span className={health?.ready ? 'status-dot' : 'status-dot waiting'} /><div><strong>{health?.ready ? 'Colorization service ready' : health ? 'Service unavailable' : 'Connecting to service…'}</strong><small>Region U-Net · 52 training images</small></div></div></div>
      <nav className="workflow" aria-label="Composition progress">{['Threat item', 'Baggage image', 'Place & blend', 'Export'].map((label, i) => <div className={`workflow-step ${step === i + 1 ? 'current' : step > i + 1 ? 'complete' : ''}`} key={label}><span>{step > i + 1 ? <Check size={13} /> : `0${i + 1}`}</span><strong>{label}</strong>{i < 3 && <ArrowRight className="step-arrow" size={14} />}</div>)}<span className="workflow-note">A little precision. A better composition.</span></nav>
      {error && <div className="error-banner" role="alert"><span>{error}</span><button className="icon-btn" aria-label="Dismiss error" onClick={() => setError('')}><X size={16} /></button></div>}
      <main className="workspace">
        <aside className="sources-panel"><div className="panel-title"><h2>Source images</h2><span className="count-pill">{Number(!!threat) + Number(!!baggage)} / 2</span></div><p className="panel-description">The building blocks of your scan.</p>
          <div className="source-heading"><span>01</span><h3>Threat item</h3>{threat && <Check className="mint" size={14} />}</div>
          <UploadCard role="threat" asset={threat} busy={uploading === 'threat'} disabled={!!uploading || maskBusy} onUpload={file => void upload('threat', file)} />
          {threat && <div className="colorized-card"><div className="small-heading"><Sparkles size={13} /><span>Region U-Net</span>{color && <span className="ready-tag">Ready</span>}</div>{color ? <img src={url(color.id)} alt="U-Net colorized threat" /> : <p className="microcopy">{colorStatus === 'running' || colorStatus === 'queued' ? 'Colorizing the selected threat…' : 'Review the threat mask, then select Colorize selected region.'}</p>}</div>}
          <div className={`source-heading baggage-heading ${!threat ? 'muted' : ''}`}><span>02</span><h3>Baggage image</h3>{baggage && <Check className="mint" size={14} />}</div>
          <UploadCard role="baggage" asset={baggage} busy={uploading === 'baggage'} disabled={!threat || !!uploading} onUpload={file => void upload('baggage', file)} />
          <div className="source-tip"><ShieldCheck size={17} /><p><strong>Your images stay here.</strong>Processing runs locally. Original images are kept unchanged.</p></div>
        </aside>
        <section className="editor-panel" aria-label="Composition editor"><div className="canvas-toolbar"><div className="view-tabs">{[['colorization', 'Colorization'], ['edit', 'Placement'], ['original', 'Original'], ['composite', 'Composite'], ['compare', 'Compare']].map(([id, text]) => <button key={id} className={view === id ? 'active' : ''} disabled={id === 'original' ? !baggage : ['composite', 'compare'].includes(id) ? !artifact : false} onClick={() => setView(id)}>{text}</button>)}</div><div className="toolbar-actions"><button className="icon-btn" title="Undo placement" aria-label="Undo placement" disabled={!history.length} onClick={undo}><Undo2 size={15} /></button><button className="icon-btn" title="Redo placement" aria-label="Redo placement" disabled={!future.length} onClick={redo}><Redo2 size={15} /></button></div></div>
          {view === 'colorization' ? <ColorizationPreview threat={threat} color={color} mask={mask} accepted={maskAccepted} status={colorStatus} onRefine={() => setMaskOpen(true)} onColorize={() => { if (threat && mask) void runColorization(threat, mask, ++generation.current); }} /> : <EditorCanvas baggage={baggage} color={color} mask={mask} placement={p} onPlace={place} artifact={artifact} view={view} zoom={zoom} compare={compare} onCompare={setCompare} />}
          <div className="canvas-footer"><span className="canvas-state"><span className={`status-dot ${artifact ? '' : 'waiting'}`} />{artifact ? 'Composite ready' : ready ? 'Placement draft' : 'Waiting for source images'}{baggage && <small>{baggage.width} × {baggage.height}</small>}</span><div className="zoom-controls"><button className="icon-btn" disabled={!baggage} aria-label="Zoom out" onClick={() => setZoom(z => Math.max(.5, z - .25))}><Minus size={14} /></button><span>{Math.round(zoom * 100)}%</span><button className="icon-btn" disabled={!baggage} aria-label="Zoom in" onClick={() => setZoom(z => Math.min(4, z + .25))}><Plus size={14} /></button><button className="icon-btn" disabled={!baggage} aria-label="Fit image" onClick={() => setZoom(1)}><Maximize size={14} /></button></div></div>
        </section>
        <aside className="inspector"><div className="panel-title"><h2>Make it fit</h2><Settings2 size={17} className="muted" /></div><p className="panel-description">A few adjustments. A natural result.</p>
          <section className="control-section"><h3><Scissors size={15} /> Threat cutout</h3><div className="cutout-controls"><select aria-label="Background removal method" disabled={!threat || maskBusy} defaultValue="" onChange={e => { if (e.target.value) void autoMask(e.target.value); e.target.value = ''; }}><option value="" disabled>{maskBusy ? 'Extracting cutout…' : 'Remove background'}</option><option value="auto">Auto · border background</option><option value="white">Remove light background</option><option value="black">Remove dark background</option><option value="grabcut">Assisted extraction · GrabCut</option></select><button className="secondary" disabled={!mask || !threat || maskBusy} onClick={() => setMaskOpen(true)}><Scissors size={14} /> Refine cutout</button></div><label className="checkbox"><input type="checkbox" disabled={!mask || maskBusy} checked={maskAccepted} onChange={e => setMaskAccepted(e.target.checked)} /><span>I’ve reviewed the cutout</span></label></section>
          <fieldset className="control-section" disabled={!ready}><h3><Move size={15} /> Placement <button type="button" className="icon-btn" aria-label="Reset placement" title="Reset placement" onClick={() => resetPlacement()}><RotateCcw size={13} /></button></h3><div className="field-grid"><NumberField label="Position X" value={p.x} min={0} max={baggage?.width ?? 8192} suffix="px" onChange={x => place({ ...p, x })} /><NumberField label="Position Y" value={p.y} min={0} max={baggage?.height ?? 8192} suffix="px" onChange={y => place({ ...p, y })} /><NumberField label="Scale" value={p.scale * 100} min={.5} max={10000} suffix="%" onChange={scale => place({ ...p, scale: scale / 100 })} /><NumberField label="Rotation" value={p.rotation} min={-180} max={180} suffix="°" onChange={rotation => place({ ...p, rotation })} /></div><p className="microcopy">Aspect ratio stays locked.</p>{ready && !fits && <p className="inline-warning">Move or resize the threat to fit inside the image.</p>}</fieldset>
          <fieldset className="control-section blend-section" disabled={!ready}><h3><Layers3 size={15} /> Blend</h3><label className="select-label">Blend mode<select aria-label="Blend mode" value={settings.mode} onChange={e => commit({ ...settings, mode: e.target.value as Settings['mode'] })}><option value="xray">X-ray blend</option><option value="overlay">Color overlay</option></select></label><p className="microcopy">{settings.mode === 'xray' ? 'Mix color with the baggage’s existing structure.' : 'Preserve the generated threat color.'}</p><label className="slider-label"><span>Strength <strong>{Math.round(settings.strength * 100)}%</strong></span><input aria-label="Blend strength" type="range" min="0" max="100" value={settings.strength * 100} onChange={e => commit({ ...settings, strength: +e.target.value / 100 })} /></label><label className="slider-label"><span>Edge softness <strong>{settings.softness.toFixed(1)} px</strong></span><input aria-label="Edge softness" type="range" min="0" max="3" step="0.1" value={settings.softness} onChange={e => commit({ ...settings, softness: +e.target.value })} /></label></fieldset>
          <div className="render-section"><button className="primary render-button" disabled={!ready || !maskAccepted || !fits || !!renderStatus || !!uploading || maskBusy} onClick={() => void render()}>{renderStatus ? <Loader2 className="spin" size={16} /> : <Sparkles size={16} />}{renderStatus === 'running' ? 'Rendering composite…' : renderStatus ? 'Waiting to render…' : 'Render composite'}{!renderStatus && <ArrowRight size={16} />}</button><p>{!ready ? 'Add both images to begin composing.' : !maskAccepted ? 'Review your cutout before rendering.' : artifact ? 'Full-resolution result ready to export.' : 'Render to apply the blend at full resolution.'}</p>{artifact && maskAccepted && <a className="bundle-link" href={url(artifact.id, 'project.zip')}><Download size={14} /> Download image + project bundle <ArrowUpRight size={13} /></a>}</div>
        </aside>
      </main>
      <footer className="app-footer"><span><ScanLine size={13} /> Built for exploration. Designed for precision.</span><button onClick={() => setHelp(true)}>Synthetic image workspace <CircleHelp size={13} /></button><span className="version">X-CAD / v0.1</span></footer>
    </div>
    {maskOpen && threat && mask && <MaskEditor source={threat} mask={mask} onClose={() => setMaskOpen(false)} onSave={result => { ++generation.current; setColor(undefined); setColorStatus(''); setMask(result); setMaskAccepted(true); setMaskOpen(false); resetPlacement(baggage, result); setView('colorization'); }} />}
    {help && <div className="modal-backdrop" onClick={() => setHelp(false)}><section className="help-modal" role="dialog" aria-modal="true" aria-labelledby="help-title" onClick={e => e.stopPropagation()}><button className="icon-btn" autoFocus aria-label="Close help" onClick={() => setHelp(false)}><X size={20} /></button><span className="eyebrow">ABOUT THE WORKSPACE</span><h2 id="help-title">A considered composition.</h2><p>Upload your test X-ray or grayscale projection. Refine its threat region, review the mask, then colorize with the U-Net trained from scratch on all 52 knife images. You can inspect and download the prediction without a baggage upload. Baggage placement remains optional.</p><p>Use the arrow keys for 1-pixel movement, or Shift + arrow for 10 pixels. Numeric controls are available for every transform.</p><p>The region model used all 52 images of one knife and scene, with no held-out split. New uploads run inference only; they never retrain the model. Blending is a visual approximation, not a physical scanner simulation. A cutout cannot remove baggage texture already overlapping the source threat.</p><p>Files stay in this app’s local storage. Download the project bundle to keep the image, masks, and recipe. The current editor session resets when you reload.</p><button className="primary" onClick={() => setHelp(false)}>Back to the workspace <ArrowRight size={15} /></button></section></div>}
  </div>;
}
