"""One-time source migration to the region colorization workflow."""
from pathlib import Path
root = Path(__file__).resolve().parents[1]
path = root/'src/App.tsx'
text = path.read_text(encoding='utf-8')
start = text.index('          {threat && <div className="colorized-card">')
end = text.index('          <div className={`source-heading baggage-heading', start)
text = text[:start] + '''          {threat && <div className="colorized-card"><div className="small-heading"><Sparkles size={13} /><span>Region U-Net</span>{color && <span className="ready-tag">Ready</span>}</div>{color ? <img src={url(color.id)} alt="U-Net colorized threat" /> : <p className="microcopy">{colorStatus === 'running' || colorStatus === 'queued' ? 'Colorizing the selected threat…' : 'Review the threat mask, then select Colorize selected region.'}</p>}</div>}
''' + text[end:]
text = text.replace("[['edit', 'Placement'],", "[['colorization', 'Colorization'], ['edit', 'Placement'],")
old = '          <EditorCanvas baggage={baggage} color={color} mask={mask} placement={p} onPlace={place} artifact={artifact} view={view} zoom={zoom} compare={compare} onCompare={setCompare} />'
assert old in text
text = text.replace(old, '''          {view === 'colorization' ? <ColorizationPreview threat={threat} color={color} mask={mask} accepted={maskAccepted} status={colorStatus} onRefine={() => setMaskOpen(true)} onColorize={() => { if (threat && mask) void runColorization(threat, mask, ++generation.current); }} /> : <EditorCanvas baggage={baggage} color={color} mask={mask} placement={p} onPlace={place} artifact={artifact} view={view} zoom={zoom} compare={compare} onCompare={setCompare} />}''')
text = text.replace('U-Net · Knife X-ray model', 'Region U-Net · 52 training images')
text = text.replace('X-CAD / IMAGE COMPOSITION', 'X-CAD / REGION COLORIZATION')
text = text.replace('Your next scan starts here.', 'Test your threat colorization.')
text = text.replace('<option value="full">Keep full image</option>', '')
text = text.replace('onSave={result => { setMask(result); setMaskAccepted(true); setMaskOpen(false); resetPlacement(baggage, result); }}', 'onSave={result => { ++generation.current; setColor(undefined); setColorStatus(\'\'); setMask(result); setMaskAccepted(true); setMaskOpen(false); resetPlacement(baggage, result); setView(\'colorization\'); }}')
text = text.replace('Upload an isolated threat X-ray or grayscale projection, then a baggage X-ray. Your existing U-Net creates the threat’s color. Review its cutout, adjust placement, and render the composite.', 'Upload your test X-ray or grayscale projection. Refine its threat region, review the mask, then colorize with the U-Net trained from scratch on all 52 knife images. You can inspect and download the prediction without a baggage upload. Baggage placement remains optional.')
text = text.replace('The knife model was trained on one object and scene.', 'The region model used all 52 images of one knife and scene, with no held-out split. New uploads run inference only; they never retrain the model.')
path.write_text(text,encoding='utf-8')
