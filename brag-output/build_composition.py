from pathlib import Path
import shutil, json

OUT = Path(__file__).resolve().parent
COMP = OUT / 'composition'
ASSETS = COMP / 'assets'
PROJECT = OUT.parent / '2D_colorization'
for obj, prefix in [('Scissors','scissors'),('Wrenches','wrenches')]:
    src = PROJECT / 'outputs/initial_run' / ('Threats_Volumes__' + obj)
    for i in range(6):
        for kind in ['preview','color']:
            shutil.copy2(src / f'view_{i:03d}_{kind}.png', ASSETS / f'{prefix}-{i}-{kind}.png')

def image(name, cls='', alt='Saved CT projection'):
    return f'<img class="{cls}" src="assets/{name}.png" alt="{alt}">'

def text(kicker, title, body, note=''):
    note_html = f'<p class="note enter">{note}</p>' if note else ''
    return f'<div class="copy"><div class="eyebrow enter">{kicker}</div><h1 class="enter">{title}</h1><p class="body enter">{body}</p>{note_html}</div>'

def scene(i, start, duration, content):
    return f'<section id="s{i}" class="scene clip" data-start="{start}" data-duration="{duration}" data-track-index="{i}"><div class="scene-inner">{content}</div></section>'

scenes=[]
scanner='''<div class="scanner-stage"><div class="scanner" data-layout-ignore>
  <div class="scanner-top"></div><div class="scanner-side"></div><div class="scanner-front"><div class="scanner-mouth"><div class="scan-beam"></div></div><div class="scanner-dot"></div></div>
  <div class="belt"><div class="belt-lines"></div></div><div class="case"><div class="case-handle"></div><div class="case-ridge"></div></div>
</div><div class="scanner-caption">AIRPORT SECURITY / TRAINING DATA</div><div class="data-missing"><span class="empty-slot"></span><span class="empty-slot"></span><span class="empty-slot"></span><b>Suitable synthetic dataset: still missing</b></div></div>'''
scenes.append(scene(0,0,9,text('THE PROBLEM','The model<br>needs data.',"We haven’t found a trustworthy synthetic dataset suited to our airport-security training needs.")+scanner))

planes=''.join(f'<div class="hero-plane hp{i}">{image("scissors-0-"+("color" if i==2 else "preview"))}{"<span>COLOR BASELINE</span>" if i==2 else ""}</div>' for i in range(3))
scenes.append(scene(1,9,7,text('OUR FIRST STEP','2D_Colorization','Build the image foundation<br>before model training.')+f'<div class="hero-stage"><div class="hero-stack">{planes}</div></div><div class="bottom-callout enter">CT volumes <span>→</span> 2D views <span>→</span> Colorization</div>'))

layers=''.join(f'<div class="volume-layer layer{i}">{image("scissors-0-preview")}</div>' for i in range(7))
scenes.append(scene(2,16,8,text('01 / INSPECT THE SOURCE','Start with<br>real CT volumes.','Load the volume. Verify its shape,<br>orientation and foreground.','2D screenshots follow a separate tinting workflow.')+f'<div class="volume-stage"><div class="volume-stack">{layers}<div class="volume-sweep"></div></div><div class="volume-label">VOLUME → PROJECTABLE GEOMETRY</div><div class="small-label">Depth illustration using a saved projection</div></div>'))

views=''.join(f'<div class="view-tile vt{i}">{image(f"scissors-{i}-preview")}<span>{label}</span></div>' for i,label in enumerate(['0°','30°','60°','90°','120°','OBLIQUE']))
scenes.append(scene(3,24,8,'<div class="wide-copy"><div class="eyebrow enter">02 / GENERATE THE VIEWS</div><h1 class="enter">One volume. Multiple perspectives.</h1><p class="body enter">Rotate the volume. Integrate attenuation into 2D transmission images.</p></div>'+f'<div class="film-stage"><div class="filmstrip">{views}</div></div><div class="metric-row enter"><b>2</b> CT volumes <span>×</span> <b>6</b> views <span>=</span> <b>12</b> projection pairs <small>Recorded initial experiment</small></div>'))

scenes.append(scene(4,32,9,'<div class="wide-copy"><div class="eyebrow enter">03 / ADD A COLOR BASELINE</div><h1 class="enter">From grayscale to false color.</h1><p class="body enter">Map CT-value proxies to color. Preserve grayscale and numerical outputs.</p></div>'+f'<div class="comparison"><div class="compare-card gray-card">{image("scissors-0-preview")}<span>GRAYSCALE PROJECTION</span></div><div class="compare-arrow">→</div><div class="compare-card color-card">{image("scissors-0-color")}<div class="color-sweep"></div><span>FALSE-COLOR BASELINE</span></div><div class="wrench-card">{image("wrenches-1-color")}<span>WRENCH EXAMPLE</span></div></div><div class="bottom-note enter">Heuristic appearance baseline · Colors are not verified material labels</div>'))

pair='''<div class="learning-visual"><div class="source-label enter">ORIGINAL RGB SCANS / STCray + PIDray</div><div class="pair-flow"><div class="pair-box brightness"><div class="pixel-grid gray-grid">'''+''.join('<i></i>' for _ in range(16))+'''</div><b>Brightness</b><span>Model input</span></div><div class="pair-link">+</div><div class="pair-box colors"><div class="pixel-grid color-grid">'''+''.join('<i></i>' for _ in range(16))+'''</div><b>Color</b><span>Target channels</span></div></div><div class="split-title enter">GROUP RELATED SCENES BEFORE SPLITTING</div><div class="split-flow"><div>TRAIN</div><div>VALIDATION</div><div>TEST</div></div><div class="small-label">Schematic pairing · Original training scans required</div></div>'''
scenes.append(scene(5,41,8,text('04 / PREPARE LEARNING DATA','Let real scans<br>teach the colors.','Create brightness–color pairs.<br>Keep related scenes in the same split.','Next stage: acquire and review original RGB references.')+pair))

blocks=''.join(f'<div class="net-block nb{i}"><span></span></div>' for i in range(7))
net=f'<div class="net-stage"><div class="net-title">U-NET COLORIZATION</div><div class="network" data-layout-ignore>{blocks}<div class="skip skip1"></div><div class="skip skip2"></div><div class="skip skip3"></div><div class="net-pulse"></div></div><div class="net-labels"><span>BRIGHTNESS + STYLE</span><span>PREDICTED COLOR</span></div><div class="eval-line enter">Train <b>→</b> Predict <b>→</b> Compare with held-out scans</div></div>'
scenes.append(scene(6,49,7,text('05 / TRAIN, PREDICT & EVALUATE','Build the model.<br>Test the result.','Train the U-Net. Predict color.<br>Evaluate against held-out references.','Workflow implemented; trained weights are not supplied.')+net))

scenes.append(scene(7,56,4,'<div class="outro-copy"><div class="eyebrow enter">THE FOUNDATION STARTS HERE</div><h1 class="enter">2D_Colorization</h1><p class="body enter">A first step toward better<br>security training data.</p><div class="outro-line enter">CT → PROJECTION → COLOR → LEARNING</div></div>'+f'<div class="outro-art"><div class="outro-image oi0">{image("scissors-0-preview")}</div><div class="outro-image oi1">{image("scissors-0-color")}</div></div>'))

css=r'''
@font-face{font-family:Calibri;src:url('assets/fonts/calibri.ttf')}@font-face{font-family:Calibri;src:url('assets/fonts/calibrib.ttf');font-weight:700}
*{box-sizing:border-box;margin:0}html,body{width:1920px;height:1080px;overflow:hidden;background:#111C2D}body{font-family:Calibri,sans-serif;color:#F4F2EC}#root{width:100%;height:100%;position:relative;overflow:hidden;background:#111C2D}
.backdrop{position:absolute;inset:0;background:radial-gradient(ellipse at 79% 46%,#26364C 0%,#111C2D 65%)}.grid{position:absolute;left:870px;top:120px;width:980px;height:850px;background-image:linear-gradient(#b8c5d512 1px,transparent 1px),linear-gradient(90deg,#b8c5d512 1px,transparent 1px);background-size:70px 70px;opacity:.42}.rail{position:absolute;left:104px;top:95px;width:1712px;height:2px;background:#536278}.brand{position:absolute;left:104px;top:43px;font-size:25px;letter-spacing:2px;font-weight:700}.edition{position:absolute;right:104px;top:45px;color:#B8C5D5;font-size:24px}.footer{position:absolute;left:104px;bottom:47px;color:#B8C5D5;font-size:24px;letter-spacing:1px}.footer-right{position:absolute;right:104px;bottom:47px;font-size:24px;color:#B8C5D5}.progress-track{position:absolute;left:104px;bottom:91px;width:1712px;height:3px;background:#48566C}.progress{height:100%;background:#F1BB63;transform-origin:left}
.scene{position:absolute;inset:0}.scene-inner{position:absolute;inset:0}.copy{position:absolute;left:104px;top:245px;width:805px}.eyebrow{color:#F1BB63;font-size:27px;font-weight:700;letter-spacing:3px;margin-bottom:27px}h1{font-size:100px;line-height:1.03;letter-spacing:-3px;font-weight:700}.body{font-size:37px;line-height:1.34;color:#DCE3EB;margin-top:34px;max-width:760px}.note{font-size:27px;line-height:1.35;color:#B8C5D5;margin-top:35px;max-width:745px}.wide-copy{position:absolute;left:104px;top:153px;right:104px}.wide-copy h1{font-size:79px}.wide-copy .body{font-size:33px;max-width:1620px;margin-top:22px}.wide-copy .eyebrow{margin-bottom:20px}
.scanner-stage{position:absolute;left:980px;top:227px;width:775px;height:648px;perspective:1400px}.scanner{position:absolute;left:75px;top:98px;width:510px;height:335px;transform-style:preserve-3d}.scanner-front{position:absolute;inset:0;border:3px solid #8E9CAA;background:#344459;transform:translateZ(70px);border-radius:18px}.scanner-top{position:absolute;width:510px;height:200px;background:#718195;transform:translateY(-100px) rotateX(90deg) translateZ(0px);border:2px solid #9BA9B8}.scanner-side{position:absolute;width:200px;height:335px;background:#253246;transform:translateX(410px) rotateY(90deg);border:2px solid #8E9CAA}.scanner-mouth{position:absolute;inset:48px 60px 55px;background:#0A1320;border:10px solid #172333;overflow:hidden}.scanner-dot{position:absolute;right:22px;top:27px;width:13px;height:13px;border-radius:50%;background:#F1BB63}.scan-beam{position:absolute;width:7px;height:100%;left:0;top:0;background:#F1BB63;box-shadow:0 0 34px #F1BB63}.belt{position:absolute;left:-50px;top:289px;width:650px;height:190px;background:#1A2638;border:4px solid #758398;transform:rotateX(70deg) translateZ(65px);transform-origin:top;overflow:hidden}.belt-lines{height:100%;background:repeating-linear-gradient(90deg,transparent 0px,transparent 32px,#687486 34px,#687486 37px)}.case{position:absolute;left:160px;top:130px;width:165px;height:145px;border:3px solid #F1BB63;border-radius:17px;background:#766447;transform:translateZ(95px);box-shadow:inset -15px -12px 0 #574D3D}.case-handle{position:absolute;left:52px;top:-25px;width:58px;height:28px;border:6px solid #F1BB63;border-bottom:0;border-radius:9px 9px 0 0}.case-ridge{position:absolute;inset:18px;background:repeating-linear-gradient(90deg,transparent 0,transparent 24px,#D4B274 26px,#D4B274 29px)}.scanner-caption{position:absolute;top:0;width:100%;text-align:center;font-size:25px;color:#B8C5D5;letter-spacing:2px}.data-missing{position:absolute;left:0;bottom:0;width:100%;display:flex;gap:14px;align-items:center;flex-wrap:wrap;justify-content:center}.empty-slot{width:95px;height:49px;border:2px dashed #9FA8B5}.data-missing b{width:100%;text-align:center;color:#F1BB63;font-size:29px;margin-top:10px}
.hero-stage{position:absolute;left:982px;top:252px;width:765px;height:545px;perspective:1500px}.hero-stack{position:absolute;left:175px;top:0;width:400px;height:510px;transform-style:preserve-3d}.hero-plane{position:absolute;inset:0;background:#FCFCFA;border:3px solid #8B98A9;box-shadow:0 20px 35px #080E1940;border-radius:12px;overflow:hidden}.hero-plane img{width:100%;height:440px;object-fit:contain}.hero-plane span{display:block;font-size:24px;text-align:center;color:#182638;font-weight:700;letter-spacing:2px}.hp0{transform:translateZ(-160px) translateX(-170px)}.hp1{transform:translateZ(0px)}.hp2{transform:translateZ(160px) translateX(170px)}.bottom-callout{position:absolute;left:104px;top:824px;font-size:31px;color:#DCE3EB;letter-spacing:1px}.bottom-callout span{padding:0 23px;color:#F1BB63}
.volume-stage{position:absolute;left:1030px;top:200px;width:700px;height:684px;perspective:1700px}.volume-stack{position:absolute;left:160px;top:70px;width:330px;height:450px;transform-style:preserve-3d}.volume-layer{position:absolute;inset:0;border:2px solid #B8C5D5;background:#F9F9F5;opacity:.66}.volume-layer img{width:100%;height:100%;object-fit:contain}.volume-sweep{position:absolute;inset:0;border:5px solid #F1BB63;background:#F1BB6317;transform:translateZ(115px)}.volume-label{position:absolute;bottom:69px;left:0;width:100%;text-align:center;font-size:26px;letter-spacing:1px;font-weight:700;color:#F1BB63}.small-label{font-size:25px;color:#B8C5D5;text-align:center;line-height:1.2}.volume-stage .small-label{position:absolute;left:0;bottom:22px;width:100%}
.film-stage{position:absolute;left:111px;top:443px;width:1698px;height:345px;perspective:2400px}.filmstrip{display:flex;gap:21px;width:100%;height:100%;transform-style:preserve-3d}.view-tile{background:#FCFCFA;width:265px;height:345px;border:3px solid #8E9CAB;border-radius:10px;overflow:hidden;box-shadow:0 20px 25px #060C1940}.view-tile img{width:100%;height:290px;object-fit:contain}.view-tile span{display:block;color:#182638;font-size:28px;text-align:center;font-weight:700}.metric-row{position:absolute;top:841px;left:116px;display:flex;align-items:center;gap:20px;font-size:31px}.metric-row b{color:#F1BB63;font-size:49px}.metric-row span{padding:0 6px;color:#B8C5D5}.metric-row small{font-size:25px;margin-left:74px;color:#B8C5D5}
.comparison{position:absolute;left:190px;top:418px;width:1550px;height:440px;perspective:1800px}.compare-card{position:absolute;top:0;width:430px;height:444px;background:#FCFCFA;border-radius:12px;border:3px solid #95A1B1;overflow:hidden;box-shadow:0 25px 35px #0003}.compare-card img{width:100%;height:387px;object-fit:contain}.compare-card span{display:block;text-align:center;color:#182638;font-size:25px;letter-spacing:1px;font-weight:700}.gray-card{left:40px}.color-card{left:632px}.compare-arrow{position:absolute;left:507px;top:160px;color:#F1BB63;font-size:82px}.color-sweep{position:absolute;top:0;bottom:52px;width:5px;background:#B77723;box-shadow:0 0 26px #F1BB63;left:0}.wrench-card{position:absolute;left:1160px;top:49px;width:300px;height:350px;background:#FCFCFA;border:3px solid #95A1B1;border-radius:12px;overflow:hidden}.wrench-card img{width:100%;height:294px;object-fit:contain}.wrench-card span{display:block;font-size:24px;color:#182638;text-align:center;font-weight:700}.bottom-note{position:absolute;left:104px;top:899px;font-size:27px;color:#B8C5D5}
.learning-visual{position:absolute;left:1000px;top:235px;width:760px;height:650px;perspective:1500px}.source-label{color:#F1BB63;font-size:26px;font-weight:700;letter-spacing:1px;text-align:center}.pair-flow{display:flex;align-items:center;justify-content:center;gap:32px;margin-top:48px}.pair-box{width:263px;height:323px;padding:27px;background:#26364C;border:2px solid #78879A;border-radius:12px;text-align:center;box-shadow:10px 15px 0 #0A1320}.pair-box b{font-size:32px;display:block;margin-top:22px}.pair-box span{color:#B8C5D5;font-size:25px;display:block;margin-top:7px}.pixel-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;height:155px}.pixel-grid i{background:#91A1B0}.gray-grid i:nth-child(3n){background:#DCE3EB}.gray-grid i:nth-child(4n){background:#526579}.color-grid i{background:#E4AA58}.color-grid i:nth-child(3n){background:#6A80BA}.color-grid i:nth-child(4n){background:#81A28D}.pair-link{color:#F1BB63;font-size:47px}.split-title{font-size:24px;color:#B8C5D5;text-align:center;margin-top:45px}.split-flow{display:flex;gap:14px;margin-top:22px}.split-flow div{flex:1;text-align:center;border:2px solid #8795A6;border-radius:6px;padding:19px 0;font-size:25px;font-weight:700;color:#F4F2EC;background:#202E41}.learning-visual .small-label{margin-top:26px}
.net-stage{position:absolute;left:990px;top:264px;width:805px;height:555px;perspective:1400px}.net-title{text-align:center;color:#F1BB63;font-size:27px;font-weight:700;letter-spacing:3px}.network{position:absolute;left:10px;top:125px;width:770px;height:290px;transform-style:preserve-3d}.net-block{position:absolute;width:62px;height:145px;top:20px;background:#879EB7;border:2px solid #D2DCE5;box-shadow:17px 12px 0 #3D5270;transform:rotateY(-22deg)}.net-block span{position:absolute;inset:12px;background:repeating-linear-gradient(0deg,transparent 0,transparent 15px,#18263844 16px,#18263844 18px)}.nb0{left:0}.nb1{left:115px;top:65px;height:120px}.nb2{left:230px;top:110px;height:95px}.nb3{left:345px;top:155px;height:72px;background:#F1BB63;box-shadow:17px 12px 0 #977442}.nb4{left:460px;top:110px;height:95px}.nb5{left:575px;top:65px;height:120px}.nb6{left:690px;top:20px;background:#F1BB63;box-shadow:17px 12px 0 #977442}.skip{position:absolute;border:2px solid #B8C5D5;border-bottom:0;border-radius:8px 8px 0 0;opacity:.7}.skip1{left:29px;top:-40px;width:693px;height:55px}.skip2{left:146px;top:0;width:464px;height:57px}.skip3{left:262px;top:53px;width:230px;height:48px}.net-pulse{position:absolute;left:23px;top:52px;width:18px;height:18px;background:#F4F2EC;border-radius:50%;box-shadow:0 0 20px #F1BB63}.net-labels{position:absolute;left:0;top:452px;width:100%;display:flex;justify-content:space-between;font-size:24px;color:#B8C5D5}.eval-line{position:absolute;left:-10px;top:529px;width:100%;font-size:27px;text-align:center}.eval-line b{color:#F1BB63;margin:0 12px}
.outro-copy{position:absolute;left:104px;top:283px;width:1110px}.outro-copy h1{font-size:112px}.outro-copy .body{font-size:44px;margin-top:34px}.outro-line{font-size:26px;letter-spacing:2px;color:#F1BB63;margin-top:59px}.outro-art{position:absolute;left:1270px;top:248px;width:445px;height:563px;perspective:1400px}.outro-image{position:absolute;top:0;width:340px;height:500px;border:3px solid #9DAABA;background:#FCFCFA;border-radius:12px;overflow:hidden}.outro-image img{height:100%;width:100%;object-fit:contain}.oi0{left:-35px}.oi1{left:90px;top:60px}
'''

js=r'''
const tl=gsap.timeline({paused:true});
const starts=[0,9,16,24,32,41,49,56], ends=[9,16,24,32,41,49,56,60];
starts.forEach((s,i)=>{
 const inner=document.querySelector('#s'+i+' .scene-inner');
 if(i>0)tl.fromTo(inner,{opacity:0,x:45},{opacity:1,x:0,duration:.55,ease:'power2.out'},s);
 if(i<7)tl.to(inner,{opacity:0,x:-26,duration:.3,ease:'power1.in'},ends[i]-.3);
 const els=document.querySelectorAll('#s'+i+' .enter');
 els.forEach((el,j)=>tl.fromTo(el,{opacity:0,y:20},{opacity:1,y:0,duration:.6,ease:'power3.out'},s+(i===0?.05:.18)+j*.16));
});
tl.fromTo('.progress',{scaleX:0},{scaleX:1,duration:60,ease:'none'},0);
tl.fromTo('.grid',{x:0,y:0},{x:-30,y:18,duration:60,ease:'none'},0);
tl.fromTo('.scanner',{rotationX:3,rotationY:-24,rotationZ:0},{rotationX:-5,rotationY:-12,rotationZ:0,duration:9,ease:'sine.inOut'},0);
tl.fromTo('.case',{x:-85},{x:70,duration:7.5,ease:'sine.inOut'},.2);
tl.fromTo('.scan-beam',{x:0},{x:345,duration:2.6,repeat:2,yoyo:true,ease:'sine.inOut'},.15);
tl.fromTo('.empty-slot',{opacity:.35},{opacity:1,duration:1.5,repeat:4,yoyo:true,ease:'sine.inOut'},0);
// beat-locked: 9.29s product plane reveal.
tl.fromTo('.hero-stack',{rotationY:-27,rotationX:7},{rotationY:-14,rotationX:-4,duration:6.6,ease:'sine.inOut'},9.29);
document.querySelectorAll('.hero-plane').forEach((el,i)=>tl.fromTo(el,{opacity:0,y:65},{opacity:1,y:0,duration:.8,ease:'power2.out'},9.29+i*.23));
tl.fromTo('.volume-stack',{rotationY:-26,rotationX:8},{rotationY:26,rotationX:-5,duration:7.8,ease:'sine.inOut'},16.1);
document.querySelectorAll('.volume-layer').forEach((el,i)=>tl.fromTo(el,{z:(i-3)*6},{z:(i-3)*36,duration:1.5,ease:'power2.inOut'},16.35));
tl.fromTo('.volume-sweep',{z:-115},{z:115,duration:2.7,repeat:1,yoyo:true,ease:'sine.inOut'},17.47);
// beat-grid: depth reveal emphasizes source preset cue at 17.47s.
document.querySelectorAll('.view-tile').forEach((el,i)=>tl.fromTo(el,{opacity:0,y:60,rotationY:-22},{opacity:1,y:0,rotationY:0,duration:.65,ease:'power2.out'},24.5+i*.3));
tl.fromTo('.filmstrip',{rotationY:-5,rotationX:3},{rotationY:5,rotationX:-2,duration:7.5,ease:'sine.inOut'},24.3);
tl.fromTo('.gray-card',{rotationY:12,x:-30,opacity:0},{rotationY:0,x:0,opacity:1,duration:.8,ease:'power2.out'},32.4);
tl.fromTo('.color-card',{rotationY:-15,x:60,opacity:0},{rotationY:0,x:0,opacity:1,duration:.8,ease:'power2.out'},33);
tl.fromTo('.wrench-card',{rotationY:-24,rotationX:5,opacity:0},{rotationY:-10,rotationX:-3,opacity:1,duration:1,ease:'power2.out'},33.6);
tl.to('.wrench-card',{rotationY:8,rotationX:3,duration:5.7,ease:'sine.inOut'},34.6);
tl.fromTo('.color-sweep',{x:0,opacity:1},{x:426,opacity:0,duration:2.6,ease:'power1.inOut'},34);
tl.fromTo('.brightness',{rotationY:20,x:-30,opacity:0},{rotationY:0,x:0,opacity:1,duration:.7,ease:'power3.out'},41.5);
tl.fromTo('.colors',{rotationY:-20,x:30,opacity:0},{rotationY:0,x:0,opacity:1,duration:.7,ease:'power3.out'},41.9);
document.querySelectorAll('.split-flow div').forEach((el,i)=>tl.fromTo(el,{opacity:0,y:22},{opacity:1,y:0,duration:.55,ease:'power2.out'},43+i*.45));
tl.fromTo('.pixel-grid',{opacity:.7},{opacity:1,duration:1.2,repeat:4,yoyo:true,ease:'sine.inOut'},42);
document.querySelectorAll('.net-block').forEach((el,i)=>tl.fromTo(el,{opacity:0,y:22},{opacity:1,y:0,duration:.45,ease:'power2.out'},49.4+i*.16));
tl.fromTo('.skip',{scaleX:0},{scaleX:1,duration:1.4,transformOrigin:'left',ease:'power2.inOut'},50);
tl.to('.net-pulse',{keyframes:[{x:115,y:45,duration:.3},{x:230,y:90,duration:.3},{x:345,y:130,duration:.3},{x:460,y:90,duration:.3},{x:575,y:45,duration:.3},{x:690,y:0,duration:.3}],ease:'none',repeat:1,repeatDelay:.6},51);
tl.fromTo('.oi0',{rotationY:-21,x:0},{rotationY:-13,x:-35,duration:3.5,ease:'sine.inOut'},56);
tl.fromTo('.oi1',{rotationY:-15,x:0},{rotationY:0,x:15,duration:3.5,ease:'sine.inOut'},56);
if(window.AUDIO_DATA){for(let f=0;f<Math.min(1800,AUDIO_DATA.frames.length);f+=3){const a=AUDIO_DATA.frames[f];tl.set('.rail',{opacity:.5+.35*(a.rms||a.bands[0]||0)},f/30);}}
window.__timelines=window.__timelines||{};window.__timelines.main=tl;
'''

audio='''<audio id="music" src="assets/music.mp3" data-start="0" data-duration="60" data-track-index="10" data-volume="0.25" data-automation="{&quot;version&quot;:1,&quot;lanes&quot;:[{&quot;target&quot;:&quot;volume&quot;,&quot;points&quot;:[{&quot;t&quot;:0,&quot;v&quot;:0},{&quot;t&quot;:1.5,&quot;v&quot;:0.25},{&quot;t&quot;:57.5,&quot;v&quot;:0.25},{&quot;t&quot;:60,&quot;v&quot;:0}]}]}"></audio>
<audio id="reveal" src="assets/reveal.ogg" data-start="9.29" data-duration="0.12" data-track-index="11" data-volume="0.28"></audio>
<audio id="scan" src="assets/scan.ogg" data-start="34" data-duration="0.11" data-track-index="12" data-volume="0.25"></audio>
<audio id="end" src="assets/reveal.ogg" data-start="56.2" data-duration="0.12" data-track-index="13" data-volume="0.25"></audio>'''
doc=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=1920,height=1080"><title>2D_Colorization — A first step</title><script src="assets/gsap.min.js"></script><script src="assets/audio-data.js"></script><style>{css}</style></head><body><div id="root" data-composition-id="main" data-start="0" data-duration="60" data-width="1920" data-height="1080"><div class="backdrop" data-layout-ignore></div><div class="grid" data-layout-ignore></div>{''.join(scenes)}<div class="brand">2D_COLORIZATION</div><div class="edition">AIRPORT SECURITY RESEARCH</div><div class="rail" data-layout-ignore></div><div class="footer">FROM CT VOLUMES TO A COLORIZATION FOUNDATION</div><div class="footer-right">STEP 01 / RESEARCH PIPELINE</div><div class="progress-track" data-layout-ignore><div class="progress"></div></div>{audio}</div><script>{js}</script></body></html>'''
# Body text uses CSS-wrapped lines instead of forced linebreaks.
import re
doc=re.sub(r'(<p[^>]*>)(.*?)(</p>)',lambda m:m[1]+m[2].replace('<br>',' ')+m[3],doc)
(COMP/'index.html').write_text(doc,encoding='utf-8')
if not (ASSETS/'audio-data.js').exists():
    (ASSETS/'audio-data.js').write_text('window.AUDIO_DATA=null;',encoding='utf-8')
(COMP/'index.motion.json').write_text(json.dumps({'duration':60,'assertions':[{'kind':'appearsBy','selector':'#s0 h1','bySec':1},{'kind':'keepsMoving','withinSelector':'#root','maxStaticSec':3}]}),encoding='utf-8')
for name in ['brag-plan.md','composition/design.md']:
    p=OUT/name
    p.write_text(p.read_text(encoding='utf-8').replace('Aptos','Calibri'),encoding='utf-8')
print('Built eight scenes, 60 seconds, 24 authentic project PNGs.')
