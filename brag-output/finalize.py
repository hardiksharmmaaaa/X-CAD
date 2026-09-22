from pathlib import Path
import subprocess, json
import re

out=Path(__file__).resolve().parent
bin_dir=Path(r'C:\Users\Hardik Sharma\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0.2-full_build\bin')
ffmpeg=str(bin_dir/'ffmpeg.exe')
ffprobe=str(bin_dir/'ffprobe.exe')
def run(args):
    subprocess.run(args,check=True)
source=out/'brag-render.mp4'
poster=out/'brag.jpg'
final=out/'brag.mp4'
run([ffmpeg,'-hide_banner','-loglevel','error','-y','-ss','37','-i',str(source),'-frames:v','1','-q:v','2',str(poster)])
run([ffmpeg,'-hide_banner','-loglevel','error','-y','-i',str(source),'-i',str(poster),'-filter_complex',"[0:v][1:v]overlay=0:0:enable='eq(n,0)'[v]",'-map','[v]','-map','0:a?','-c:v','libx264','-crf','18','-preset','medium','-pix_fmt','yuv420p','-c:a','copy','-frames:v','1800','-t','60','-movflags','+faststart',str(final)])
data=json.loads(subprocess.check_output([ffprobe,'-v','error','-show_format','-show_streams','-of','json',str(final)]))
video=next(s for s in data['streams'] if s['codec_type']=='video')
audio=next(s for s in data['streams'] if s['codec_type']=='audio')
assert video['width']==1920 and video['height']==1080
assert video['r_frame_rate']=='30/1'
assert int(video['nb_frames'])==1800
assert abs(float(data['format']['duration'])-60)<.05
run([ffmpeg,'-hide_banner','-loglevel','error','-i',str(final),'-f','null','-'])
sound=subprocess.run([ffmpeg,'-hide_banner','-i',str(final),'-vn','-af','volumedetect','-f','null','-'],capture_output=True,text=True,check=True)
levels=re.findall(r'(mean_volume|max_volume): ([\-\w.]+) dB',sound.stderr)
assert levels and all(value!='-inf' for _,value in levels), 'Audio must be non-silent'
(out/'audio-verification.json').write_text(json.dumps(dict(levels),indent=2),encoding='utf-8')
(out/'verification.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
times=[2,12,20,28,37,45,53,58.5]
for i,t in enumerate(times):
    run([ffmpeg,'-hide_banner','-loglevel','error','-y','-ss',str(t),'-i',str(final),'-frames:v','1','-vf','scale=640:360',str(out/f'review-{i}.png')])
from PIL import Image,ImageDraw
sheet=Image.new('RGB',(1280,4*395),'#111C2D')
draw=ImageDraw.Draw(sheet)
for i,t in enumerate(times):
    x=(i%2)*640;y=(i//2)*395
    sheet.paste(Image.open(out/f'review-{i}.png'),(x,y))
    draw.text((x+15,y+367),f'{t:05.1f} seconds',fill='#F4F2EC')
sheet.save(out/'review-contact-sheet.jpg',quality=94)
print(json.dumps({'duration':data['format']['duration'],'resolution':[video['width'],video['height']],'frames':video['nb_frames'],'fps':video['r_frame_rate'],'audio':audio['codec_name'],'bytes':final.stat().st_size,'file':str(final)},indent=2))
