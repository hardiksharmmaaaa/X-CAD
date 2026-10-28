from pathlib import Path
root = Path(__file__).resolve().parents[1]
path = root/'src/MaskEditor.tsx'
text = path.read_text(encoding='utf-8')
needle = '<div className="mask-tools">'
assert needle in text
text = text.replace(needle, needle + '''<button disabled={!ready || busy} className={tool === 'box' ? 'selected' : ''} onClick={() => setTool('box')}><ScanLine size={15} /> Draw threat box</button><button disabled={!ready || busy || !hasBox} onClick={() => void generateMask()}>{busy ? <Loader2 className="spin" size={15} /> : <ScanLine size={15} />}Generate SAM mask</button>''')
text = text.replace('drawing.current = true; last.current = null; stroke(e);', 'drawing.current = true; last.current = null; boxStart.current = null; stroke(e);')
text = text.replace('Bright pixels are kept. Dimmed pixels will be removed.', 'Draw a box around the threat, generate a SAM mask, then correct with Keep/Remove. Bright pixels are included.')
path.write_text(text,encoding='utf-8')
path = root/'src/styles.css'
text = path.read_text(encoding='utf-8')
text += '''
.colorization-workspace{padding:28px 22px;flex:1;display:flex;flex-direction:column;justify-content:center;gap:22px;background:#111a14}
.test-heading h2{font-size:23px;font-weight:400;margin:9px 0}.test-heading p,.test-note{font-size:12px;line-height:1.7;color:#9bb6a5}
.test-panels{display:grid;grid-template-columns:1fr 1fr;gap:14px}.test-panels figure{margin:0;min-width:0;border:1px solid #354a3c;border-radius:7px;overflow:hidden;background:#fff}
.test-panels figcaption{font-size:10px;padding:12px;background:#1c2b21;color:#b9cebf;min-height:40px}
.test-panels img{display:block;width:100%;height:340px;object-fit:contain}.test-empty{height:300px;display:grid;place-items:center;text-align:center;padding:20px;color:#829487;background:#152018;font-size:13px}
.test-actions{display:flex;align-items:center;justify-content:center;gap:10px;flex-wrap:wrap}.test-actions a{display:inline-flex;gap:7px;align-items:center;text-decoration:none}.test-note{text-align:center;font-size:11px}
@media(max-width:1250px){.canvas-toolbar{height:auto;min-height:54px}.view-tabs{flex-wrap:wrap}.test-panels{grid-template-columns:1fr}.test-panels img{height:240px}.colorization-workspace{padding:20px 14px}}
@media(max-width:700px){.test-panels{grid-template-columns:1fr 1fr}.test-panels img{height:230px}.test-heading h2{font-size:20px}.test-panels figcaption{font-size:9px}.test-actions .primary{width:100%}}
'''
path.write_text(text,encoding='utf-8')
