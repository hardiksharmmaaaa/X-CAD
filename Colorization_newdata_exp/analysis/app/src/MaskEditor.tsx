import { useEffect, useRef, useState } from 'react';
import { Check, X, Paintbrush, Eraser, Undo2, RotateCcw, Loader2, ScanLine } from 'lucide-react';
import { type Asset, type Mask, type Job, post, waitJob, request, url } from './api';

export default function MaskEditor({ source, mask, onSave, onClose }: { source: Asset; mask: Mask; onSave: (mask: Mask) => void; onClose: () => void }) {
  const display = useRef<HTMLCanvasElement>(null);
  const matte = useRef<HTMLCanvasElement>(document.createElement('canvas'));
  const original = useRef<HTMLImageElement>(new Image());
  const scratch = useRef<HTMLCanvasElement>(document.createElement('canvas'));
  const history = useRef<ImageData[]>([]);
  const drawing = useRef(false);
  const last = useRef<{ x: number; y: number } | null>(null);
  const [tool, setTool] = useState<'keep' | 'remove' | 'box'>('box');
  const box = useRef<number[] | null>(null);
  const boxStart = useRef<{ x: number; y: number } | null>(null);
  const [hasBox, setHasBox] = useState(false);
  const [radius, setRadius] = useState(Math.max(4, Math.round(source.width / 60)));
  const [busy, setBusy] = useState(false);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState('');
  const closeRef = useRef<HTMLButtonElement>(null);

  const paintDisplay = () => {
    const ctx = display.current?.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, source.width, source.height);
    ctx.globalAlpha = .24; ctx.drawImage(original.current, 0, 0); ctx.globalAlpha = 1;
    const s = scratch.current.getContext('2d')!;
    s.clearRect(0, 0, source.width, source.height);
    s.globalCompositeOperation = 'source-over'; s.drawImage(matte.current, 0, 0);
    s.globalCompositeOperation = 'source-in'; s.drawImage(original.current, 0, 0);
    s.globalCompositeOperation = 'source-over'; ctx.drawImage(scratch.current, 0, 0);
    if (box.current) {
      const [x0,y0,x1,y1] = box.current;
      ctx.strokeStyle = '#25baff'; ctx.lineWidth = Math.max(2, source.width / 250);
      ctx.strokeRect(x0,y0,x1-x0,y1-y0);
    }
  };
  useEffect(() => {
    let cancelled = false;
    closeRef.current?.focus();
    for (const c of [matte.current, scratch.current]) { c.width = source.width; c.height = source.height; }
    const image = new Image(); const maskImage = new Image();
    const load = (img: HTMLImageElement, src: string) => new Promise<void>((resolve, reject) => { img.onload = () => resolve(); img.onerror = reject; img.src = src; });
    Promise.all([load(image, url(source.id, 'normalized.png')), load(maskImage, url(mask.id, 'mask.png'))]).then(() => {
      if (cancelled) return;
      original.current = image;
      const ctx = matte.current.getContext('2d', { willReadFrequently: true })!;
      ctx.drawImage(maskImage, 0, 0);
      const pixels = ctx.getImageData(0, 0, source.width, source.height);
      for (let i = 0; i < pixels.data.length; i += 4) { pixels.data[i + 3] = pixels.data[i]; pixels.data[i] = pixels.data[i + 1] = pixels.data[i + 2] = 255; }
      ctx.putImageData(pixels, 0, 0); history.current = [pixels]; paintDisplay(); setReady(true);
    }).catch(() => setError('Could not load the cutout. Close this panel and try again.'));
    return () => { cancelled = true; };
  }, [source.id, mask.id]);

  const stroke = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawing.current) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const p = { x: Math.max(0,Math.min(source.width,(e.clientX - rect.left) / rect.width * source.width)), y: Math.max(0,Math.min(source.height,(e.clientY - rect.top) / rect.height * source.height)) };
    if (tool === 'box') {
      if (!boxStart.current) boxStart.current = p;
      const a = boxStart.current;
      box.current = [Math.min(a.x,p.x),Math.min(a.y,p.y),Math.max(a.x,p.x),Math.max(a.y,p.y)];
      setHasBox(Math.abs(a.x-p.x) > 2 && Math.abs(a.y-p.y) > 2);
      paintDisplay(); return;
    }
    const ctx = matte.current.getContext('2d')!;
    ctx.globalCompositeOperation = tool === 'keep' ? 'source-over' : 'destination-out';
    ctx.strokeStyle = 'white'; ctx.fillStyle = 'white'; ctx.lineWidth = radius * 2; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(last.current?.x ?? p.x, last.current?.y ?? p.y); ctx.lineTo(p.x, p.y); ctx.stroke();
    ctx.beginPath(); ctx.arc(p.x, p.y, radius, 0, Math.PI * 2); ctx.fill();
    ctx.globalCompositeOperation = 'source-over'; last.current = p; paintDisplay();
  };
  const generateMask = async () => {
    if (!box.current || !hasBox) return;
    setBusy(true); setError('');
    try {
      const result = await waitJob(await post<Job>('/segmentations', { asset_id: source.id, box: box.current }), () => {});
      const image = new Image();
      await new Promise<void>((resolve,reject) => { image.onload=()=>resolve(); image.onerror=()=>reject(new Error('Could not load SAM mask.')); image.src=url(result.id,'mask.png'); });
      const ctx = matte.current.getContext('2d')!;
      history.current.push(ctx.getImageData(0,0,source.width,source.height));
      ctx.clearRect(0,0,source.width,source.height); ctx.drawImage(image,0,0);
      const pixels=ctx.getImageData(0,0,source.width,source.height);
      for(let i=0;i<pixels.data.length;i+=4){ pixels.data[i+3]=pixels.data[i]; pixels.data[i]=pixels.data[i+1]=pixels.data[i+2]=255; }
      ctx.putImageData(pixels,0,0); box.current=null; setHasBox(false); setTool('remove'); paintDisplay();
    } catch(e) { setError((e as Error).message); } finally { setBusy(false); }
  };
  const save = async () => {
    setBusy(true); setError('');
    try {
      const canvas = document.createElement('canvas'); canvas.width = source.width; canvas.height = source.height;
      const ctx = canvas.getContext('2d')!; ctx.fillStyle = 'black'; ctx.fillRect(0, 0, canvas.width, canvas.height); ctx.drawImage(matte.current, 0, 0);
      const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob(b => b ? resolve(b) : reject(new Error('Could not save mask.')), 'image/png'));
      const form = new FormData(); form.append('source_id', source.id); form.append('file', blob, 'mask.png');
      onSave(await request<Mask>('/masks', { method: 'POST', body: form }));
    } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };
  return <div className="modal-backdrop" onKeyDown={e => {
    if (e.key === 'Escape' && !busy) onClose();
    if (e.key === 'Tab') {
      const elements = e.currentTarget.querySelectorAll<HTMLElement>('button:not(:disabled),input');
      const first = elements[0], end = elements[elements.length - 1];
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); end.focus(); }
      if (!e.shiftKey && document.activeElement === end) { e.preventDefault(); first.focus(); }
    }
  }}><section className="mask-modal" role="dialog" aria-modal="true" aria-labelledby="mask-title">
    <header><div><span className="eyebrow">CUTOUT WORKSPACE</span><h2 id="mask-title">Keep what matters.</h2><p>Draw a box around the threat, generate a SAM mask, then correct with Keep/Remove. Bright pixels are included.</p></div><button ref={closeRef} className="icon-btn" aria-label="Close cutout editor" disabled={busy} onClick={onClose}><X size={20} /></button></header>
    <div className="mask-tools"><button disabled={!ready || busy} className={tool === 'box' ? 'selected' : ''} onClick={() => setTool('box')}><ScanLine size={15} /> Draw threat box</button><button disabled={!ready || busy || !hasBox} onClick={() => void generateMask()}>{busy ? <Loader2 className="spin" size={15} /> : <ScanLine size={15} />}Generate SAM mask</button><button className={tool === 'keep' ? 'selected' : ''} onClick={() => setTool('keep')}><Paintbrush size={15} /> Keep</button><button className={tool === 'remove' ? 'selected' : ''} onClick={() => setTool('remove')}><Eraser size={15} /> Remove</button><label>Brush <input aria-label="Brush radius" type="range" min="1" max={Math.max(20, Math.round(source.width / 8))} value={radius} onChange={e => setRadius(+e.target.value)} /><span>{radius}px</span></label><button disabled={!ready || busy} onClick={() => { if (history.current.length > 1) { const pixels = history.current.pop()!; matte.current.getContext('2d')!.putImageData(pixels, 0, 0); paintDisplay(); } }}><Undo2 size={15} /> Undo</button><button disabled={!ready || busy} onClick={() => { matte.current.getContext('2d')!.putImageData(history.current[0], 0, 0); paintDisplay(); }}><RotateCcw size={15} /> Reset</button></div>
    <div className="mask-surface checker"><canvas ref={display} width={source.width} height={source.height} aria-label="Paint threat cutout" onPointerDown={e => { if (!ready || busy) return; e.currentTarget.setPointerCapture(e.pointerId); history.current.push(matte.current.getContext('2d')!.getImageData(0, 0, source.width, source.height)); if (history.current.length > 9) history.current.splice(1, 1); drawing.current = true; last.current = null; boxStart.current = null; stroke(e); }} onPointerMove={stroke} onPointerUp={() => { drawing.current = false; last.current = null; }} onPointerCancel={() => { drawing.current = false; }} /></div>
    {error && <p className="error" role="alert">{error}</p>}
    <footer><p>Check edges and remove any remaining source background.</p><button className="primary" disabled={!ready || busy} onClick={save}>{busy ? <Loader2 className="spin" size={16} /> : <Check size={16} />}Use this cutout</button></footer>
  </section></div>;
}
