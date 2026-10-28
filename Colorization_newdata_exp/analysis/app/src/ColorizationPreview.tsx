import { Download, Loader2, Scissors, Sparkles } from 'lucide-react';
import { type Asset, type Mask, url } from './api';

export default function ColorizationPreview({ threat, color, mask, accepted, status, onRefine, onColorize }: {
  threat?: Asset; color?: Asset; mask?: Mask; accepted: boolean; status: string;
  onRefine: () => void; onColorize: () => void;
}) {
  const busy = status === 'queued' || status === 'running';
  return <div className="colorization-workspace">
    <div className="test-heading"><span className="eyebrow">REGION COLORIZATION TEST</span>
      <h2>{color ? 'Compare your result.' : 'Select the threat. See its colors.'}</h2>
      <p>Upload your test image, review the threat mask, then colorize. A separate baggage image is optional.</p>
    </div>
    <div className="test-panels">
      <figure><figcaption>{color ? 'Brightness input · selected region' : 'Uploaded test image'}</figcaption>
        {threat ? <img src={color ? url(color.id, 'input.png') : url(threat.id, 'normalized.png')} alt={color ? 'Region brightness input' : 'Test image before colorization'} /> : <div className="test-empty">Upload a threat image to begin.</div>}
      </figure>
      <figure><figcaption>{color ? 'Predicted color · region U-Net' : 'Threat mask · white pixels are selected'}</figcaption>
        {color ? <img src={url(color.id)} alt="Region model colorization result" /> : mask ? <img src={url(mask.id, 'mask.png')} alt="Selected threat mask" /> : <div className="test-empty">Your selected region will appear here.</div>}
      </figure>
    </div>
    <div className="test-actions">
      <button className="secondary" disabled={!threat || !mask || busy} onClick={onRefine}><Scissors size={15} /> Refine threat region</button>
      <button className="primary" disabled={!threat || !mask || !accepted || busy} onClick={onColorize}>
        {busy ? <Loader2 size={15} className="spin" /> : <Sparkles size={15} />}
        {busy ? 'Colorizing selected region…' : color ? 'Colorize again' : 'Colorize selected region'}
      </button>
      {color && <a className="secondary" href={url(color.id, 'rgba.png')}><Download size={15} /> Download threat PNG</a>}
    </div>
    <p className="test-note">{!threat ? 'Use the threat upload on the left.' : !accepted ? 'For a full scan, open Refine threat region and draw a box for SAM. Check the mask before colorizing.' : 'Only the selected threat region is sent to the U-Net. Editing the mask clears the previous prediction.'}</p>
  </div>;
}
