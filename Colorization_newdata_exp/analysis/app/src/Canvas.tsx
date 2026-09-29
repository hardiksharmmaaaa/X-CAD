import { useEffect, useRef, useState } from 'react';
import { Stage, Layer, Image as KImage, Transformer } from 'react-konva';
import Konva from 'konva';
import { ScanLine, ImagePlus, Move, MousePointer2 } from 'lucide-react';
import { type Asset, type Mask, type Placement, url } from './api';

export function useImage(src?: string) {
  const [image, setImage] = useState<HTMLImageElement>();
  useEffect(() => {
    setImage(undefined);
    if (!src) return;
    const img = new Image();
    let alive = true;
    img.onload = () => { if (alive) setImage(img); };
    img.src = src;
    return () => { alive = false; };
  }, [src]);
  return image;
}

export function useCutout(color?: Asset, mask?: Mask) {
  const colored = useImage(color && url(color.id, 'image.png'));
  const matte = useImage(mask && url(mask.id, 'mask.png'));
  const [image, setImage] = useState<HTMLCanvasElement>();
  useEffect(() => {
    setImage(undefined);
    if (!colored || !matte || !mask) return;
    const [x0, y0, x1, y1] = mask.bounds;
    const canvas = document.createElement('canvas');
    canvas.width = x1 - x0; canvas.height = y1 - y0;
    const ctx = canvas.getContext('2d')!;
    ctx.drawImage(matte, x0, y0, canvas.width, canvas.height, 0, 0, canvas.width, canvas.height);
    const alpha = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    ctx.drawImage(colored, x0, y0, canvas.width, canvas.height, 0, 0, canvas.width, canvas.height);
    const data = ctx.getImageData(0, 0, canvas.width, canvas.height);
    for (let i = 0; i < data.data.length; i += 4) data.data[i + 3] = alpha[i];
    ctx.putImageData(data, 0, 0);
    setImage(canvas);
  }, [colored, matte, mask]);
  return image;
}

type Props = { baggage?: Asset; color?: Asset; mask?: Mask; placement: Placement; onPlace: (p: Placement) => void; artifact?: Asset; view: string; zoom: number; compare: number; onCompare: (n: number) => void };

export default function EditorCanvas({ baggage, color, mask, placement, onPlace, artifact, view, zoom, compare, onCompare }: Props) {
  const holder = useRef<HTMLDivElement>(null);
  const node = useRef<Konva.Image>(null);
  const transformer = useRef<Konva.Transformer>(null);
  const [size, setSize] = useState({ width: 600, height: 450 });
  const background = useImage(baggage && url(baggage.id, 'normalized.png'));
  const rendered = useImage(artifact && url(artifact.id));
  const cutout = useCutout(color, mask);
  const draft = view === 'edit';
  useEffect(() => {
    const el = holder.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => setSize({ width: entry.contentRect.width, height: entry.contentRect.height }));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    if (transformer.current && node.current && draft) { transformer.current.nodes([node.current]); transformer.current.getLayer()?.batchDraw(); }
  }, [cutout, draft, baggage]);
  const fit = baggage ? Math.min((size.width - 72) / baggage.width, (size.height - 72) / baggage.height, 1) : 1;
  const factor = Math.max(.01, fit * zoom);
  const width = baggage ? baggage.width * factor : 0;
  const height = baggage ? baggage.height * factor : 0;
  const renderedView = Boolean(artifact && rendered && view !== 'edit' && view !== 'original');
  return <div className="canvas-holder" ref={holder}>
    {!baggage ? <div className="empty-canvas">
      <div className="scan-illustration"><div className="scan-corner tl" /><div className="scan-corner tr" /><div className="scan-corner bl" /><div className="scan-corner br" /><div className="bag-outline"><div className="bag-handle" /><ScanLine size={54} strokeWidth={1} /></div><div className="scan-beam" /></div>
      <span className="eyebrow">YOUR COMPOSITION STARTS HERE</span><h2>A new perspective.<br /><span>One image at a time.</span></h2>
      <p>Upload a threat item, add a baggage scan,<br />and bring them together in one workspace.</p>
      <div className="empty-hints"><span><ImagePlus size={15} /> Upload</span><i /><span><ScanLine size={15} /> Colorize</span><i /><span><Move size={15} /> Compose</span></div>
    </div> : <div className="canvas-scroll"><div className="image-surface" style={{ width, height }}>
      <Stage width={width} height={height} scaleX={factor} scaleY={factor}>
        <Layer>
          {background && <KImage image={background} width={baggage.width} height={baggage.height} />}
          {renderedView && rendered && <KImage image={rendered} width={view === 'compare' ? baggage.width * compare / 100 : baggage.width} height={baggage.height} crop={view === 'compare' ? { x: 0, y: 0, width: rendered.width * compare / 100, height: rendered.height } : undefined} />}
          {draft && cutout && <KImage ref={node} image={cutout} x={placement.x} y={placement.y} offsetX={cutout.width / 2} offsetY={cutout.height / 2}
            width={cutout.width} height={cutout.height} scaleX={placement.scale} scaleY={placement.scale} rotation={placement.rotation} draggable
            onDragEnd={e => onPlace({ ...placement, x: Math.max(0, Math.min(baggage.width, e.target.x())), y: Math.max(0, Math.min(baggage.height, e.target.y())) })}
            onTransformEnd={() => { const n = node.current!; onPlace({ x: Math.max(0, Math.min(baggage.width, n.x())), y: Math.max(0, Math.min(baggage.height, n.y())), scale: Math.min(100, Math.max(.005, n.scaleX())), rotation: ((n.rotation() + 540) % 360) - 180 }); }} />}
          {draft && cutout && <Transformer ref={transformer} keepRatio flipEnabled={false} enabledAnchors={['top-left', 'top-right', 'bottom-left', 'bottom-right']} borderStroke="#68dfbc" anchorStroke="#68dfbc" anchorFill="#12251e" anchorSize={9} rotateAnchorOffset={26} boundBoxFunc={(oldBox, newBox) => Math.abs(newBox.width) < 8 || Math.abs(newBox.height) < 8 ? oldBox : newBox} />}
        </Layer>
      </Stage>
      {view === 'compare' && renderedView && <div className="comparison-line" style={{ left: `${compare}%` }}><span>↔</span></div>}
    </div></div>}
    {baggage && <div className="canvas-caption"><MousePointer2 size={13} />{draft ? 'Drag to position · corners to resize · handle to rotate' : view === 'original' ? 'Original baggage scan' : 'Server-rendered composite'}</div>}
    {baggage && view === 'compare' && artifact && <div className="compare-control"><span>Composite</span><input aria-label="Comparison split" type="range" min="0" max="100" value={compare} onChange={e => onCompare(+e.target.value)} /><span>Original</span></div>}
  </div>;
}
