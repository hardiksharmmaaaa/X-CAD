"""Local box + SAM / paint editor for training masks or future test images."""
import argparse
import json
import tkinter as tk
from tkinter import messagebox, ttk
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageTk

import _bootstrap  # noqa: F401
from threat_colorization.data import ROOT, mask_hash, read_image, read_mask, write_json
from threat_colorization.masks import sam_predictor


class Editor:
    def __init__(self, window, args):
        self.window, self.args = window, args
        self.rgb = read_image(args.image)
        self.height, self.width = self.rgb.shape[:2]
        self.scale = min(1.7, 950/self.width, 760/self.height)
        self.mask = Image.new('L', (self.width,self.height), 0)
        if args.mask.exists():
            self.mask = Image.fromarray(read_mask(args.mask, self.rgb.shape[:2]).astype(np.uint8)*255)
        self.undo, self.box, self.start, self.predictor = None, None, None, None
        window.title('Threat mask editor — '+args.image.name)
        bar = ttk.Frame(window, padding=8)
        bar.pack(fill='x')
        self.mode = tk.StringVar(value='Box')
        for label in ['Box','Paint threat','Erase background']:
            ttk.Radiobutton(bar,text=label,variable=self.mode,value=label).pack(side='left',padx=5)
        self.radius = tk.IntVar(value=5)
        ttk.Label(bar,text='Brush radius').pack(side='left')
        tk.Scale(bar,from_=1,to=30,orient='horizontal',variable=self.radius).pack(side='left')
        ttk.Button(bar,text='Generate SAM mask',command=self.segment).pack(side='left',padx=5)
        ttk.Button(bar,text='Undo',command=self.revert).pack(side='left')
        ttk.Button(bar,text='Save reviewed mask',command=self.save).pack(side='left',padx=5)
        self.canvas = tk.Canvas(window,width=round(self.width*self.scale),height=round(self.height*self.scale))
        self.canvas.pack()
        self.status = tk.StringVar(value='Draw a box around the threat, generate a mask, then correct with paint/erase. Pink = included pixels.')
        ttk.Label(window,textvariable=self.status,padding=8).pack()
        self.canvas.bind('<ButtonPress-1>',self.press)
        self.canvas.bind('<B1-Motion>',self.drag)
        self.canvas.bind('<ButtonRelease-1>',self.release)
        self.render()

    def coordinates(self,event):
        return (max(0,min(self.width-1,event.x/self.scale)),max(0,min(self.height-1,event.y/self.scale)))

    def press(self,event):
        self.start = self.coordinates(event)
        self.undo = self.mask.copy()
        if self.mode.get() != 'Box':
            self.paint(event)

    def drag(self,event):
        if self.start is None:
            return
        if self.mode.get() == 'Box':
            x,y = self.coordinates(event)
            self.box = [min(x,self.start[0]),min(y,self.start[1]),max(x,self.start[0]),max(y,self.start[1])]
            self.render()
        else:
            self.paint(event)

    def release(self,event):
        self.drag(event)
        self.start = None

    def paint(self,event):
        x,y = self.coordinates(event)
        r = self.radius.get()
        ImageDraw.Draw(self.mask).ellipse((x-r,y-r,x+r,y+r),fill=255 if self.mode.get()=='Paint threat' else 0)
        self.render()

    def render(self):
        view = self.rgb.astype(float)
        mask = np.asarray(self.mask)>0
        view[mask] = view[mask]*.5+np.array([255,0,160])*.5
        image = Image.fromarray(view.astype(np.uint8)).resize((round(self.width*self.scale),round(self.height*self.scale)))
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.delete('all')
        self.canvas.create_image(0,0,image=self.photo,anchor='nw')
        if self.box:
            self.canvas.create_rectangle(*[v*self.scale for v in self.box],outline='#00aaff',width=2)

    def segment(self):
        if not self.box or self.box[2]-self.box[0]<2 or self.box[3]-self.box[1]<2:
            messagebox.showerror('Box required','Draw a box around the threat first.')
            return
        try:
            self.status.set('Generating mask…')
            self.window.update_idletasks()
            if self.predictor is None:
                self.predictor = sam_predictor(self.args.checkpoint,device=self.args.device)
                self.predictor.set_image(self.rgb)
            masks,scores,_ = self.predictor.predict(box=np.array(self.box),multimask_output=True)
            self.undo = self.mask.copy()
            self.mask = Image.fromarray(masks[int(np.argmax(scores))].astype(np.uint8)*255)
            self.render()
            self.status.set('Review the blade, handle, holes, and nearby baggage. Paint/erase before saving.')
        except Exception as exc:
            messagebox.showerror('Mask generation failed',str(exc))
            self.status.set('You can still draw a mask with the paint tool.')

    def revert(self):
        if self.undo is not None:
            self.mask,self.undo = self.undo,self.mask
            self.render()

    def save(self):
        mask = np.asarray(self.mask)>0
        if not mask.any() or mask.all():
            messagebox.showerror('Invalid mask','Include threat pixels and exclude background pixels.')
            return
        self.args.mask.parent.mkdir(parents=True,exist_ok=True)
        self.mask.save(self.args.mask)
        manifest = ROOT/'data/train_manifest.json'
        if manifest.exists():
            payload = json.loads(manifest.read_text())
            for row in payload['records']:
                if (ROOT/row['image']).resolve()==self.args.image.resolve() and (ROOT/row['mask']).resolve()==self.args.mask.resolve():
                    row.update(status='reviewed',mask_sha256=mask_hash(mask),reviewer='user in local mask editor')
                    write_json(manifest,payload)
                    break
        self.status.set(f'Saved reviewed mask: {self.args.mask}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path,required=True)
    p.add_argument('--mask',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,default=ROOT/'weights/sam_vit_b_01ec64.pth')
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    window = tk.Tk()
    Editor(window,args)
    window.mainloop()
