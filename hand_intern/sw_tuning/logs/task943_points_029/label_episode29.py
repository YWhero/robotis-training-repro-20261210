"""Episode29 points selected visually in all 25 sampled frames.

Manual coordinates below refer to 400x450 inspection tiles made from the
native x[0:560], y[0:640] crop, excluding each tile's 24px title. Saved points
are converted back to original 1280x720 coordinates; dataset media is untouched.
This script prepares candidates only, without running SAM or editing app code.
"""
from pathlib import Path
import json
import cv2
from PIL import Image, ImageDraw
from labeling_storage import Dataset, atomic_json

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
DATA=ROOT.parent/'data/lerobot/Task_000943_SH5_head_tactile_lerobot_v21'

PAD=[[[225,245],[260,255]] for _ in range(10)]+[
    [[250,240],[275,255]],  # 200
    [[260,245],[283,258]],  # 220
    [[265,245],[285,266]],  # 240
    [[268,255],[280,275]],  # 260
    [[270,260],[280,280]],  # 280
    [[270,248],[280,265]],  # 300
    [[270,215],[276,240]],  # 320
    [[245,108],[265,135]],  # 340
    [[230,35],[240,60]],    # 360
    [[230,50],[245,80]],    # 380
    [[225,55],[250,83]],    # 400
    [[200,70],[215,100]],   # 420
    [[180,100],[205,125]],  # 440
    [[165,110],[185,140]],  # 460
    [[135,137],[160,157]],  # 480
]
HAND=[
    [[20,95],[105,75],[105,175]],
    [[20,95],[105,75],[105,175]],
    [[20,95],[105,75],[105,175]],
    [[100,50],[20,120],[105,175]],
    [[75,45],[20,105],[105,180]],
    [[55,45],[15,115],[105,180]],
    [[55,45],[15,110],[105,175]],
    [[40,50],[75,20],[120,115]],
    [[30,35],[90,80],[160,115]],
    [[30,50],[120,95],[180,145]],
    [[80,60],[180,60],[150,165]],
    [[135,105],[255,130],[190,215]],
    [[175,175],[270,175],[210,250]],
    [[190,190],[275,185],[215,260]],
    [[190,205],[275,190],[215,270]],
    [[205,235],[285,224],[232,290]],
    [[205,215],[275,195],[230,265]],
    [[145,105],[230,40],[235,150]],
    [[140,70],[215,82]],
    [[145,90],[210,104]],
    [[130,100],[200,119]],
    [[115,35],[110,112],[190,133]],
    [[100,60],[90,125],[170,155]],
    [[55,65],[120,35],[100,163]],
    [[45,85],[100,55],[95,185]],
]

def native(points):return [[round(x*560/400),round(y*640/450)] for x,y in points]

def main():
    ds=Dataset(DATA);mapping=json.loads((OUT/'ep029/mapping.json').read_text())
    frames=mapping['frames'];assert frames==list(range(0,ds.episode(29)['length'],20))
    assert len(frames)==len(PAD)==len(HAND)==25
    objects=[{'id':1,'name':'target_pad_package','prompts':[]},{'id':2,'name':'left_gripper','prompts':[]}]
    cap=cv2.VideoCapture(str(ds.video(29)))
    sheet=Image.new('RGB',(1280,344*((len(frames)+3)//4)));draw=ImageDraw.Draw(sheet)
    color_checks=[]
    for j,f in enumerate(frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok
        positive=[native(PAD[j]),native(HAND[j])]
        for k,obj in enumerate(objects):
            neg=[[1160,180],[800,420],[600,80],[700,650]]+positive[1-k][:2]
            if k==0 and f<=280:neg.append([390,240])
            obj['prompts'].append({'frame':f,'points':positive[k]+neg,'labels':[1]*len(positive[k])+[0]*len(neg)})
            for x,y in positive[k]:
                gray=float(im[max(0,y-2):y+3,max(0,x-2):x+3].mean())
                if (k==0 and gray<110) or (k==1 and gray>150):
                    color_checks.append({'frame':f,'label':obj['name'],'point':[x,y],'mean':round(gray,1)})
        # Inspection crop only, with points shown on actual source frames.
        tile=Image.fromarray(cv2.cvtColor(cv2.resize(im[:640,:640],(320,320)),cv2.COLOR_BGR2RGB))
        td=ImageDraw.Draw(tile)
        for pts,color in zip(positive,('#00ff44','#00ddff')):
            for x,y in pts:
                x,y=x/2,y/2;td.ellipse((x-3,y-3,x+3,y+3),fill=color,outline='black')
        x,y=j%4*320,j//4*344
        sheet.paste(tile,(x,y+24));draw.text((x+3,y+3),f'ep29 sample{j} frame{f}',fill='white')
    cap.release()
    seed={'schema_version':2,'episode':29,'camera':ds.camera,'frame':0,'width':1280,'height':720,
          'instruction':ds.instruction(29,0),'objects':objects}
    ds.validate_seed(seed)
    atomic_json(OUT/'ep029/seed.json',seed)
    atomic_json(OUT/'ep029/color_checks.json',color_checks)
    sheet.save(OUT/'ep029/points.jpg',quality=95)
    print('frames',len(frames),'color_checks',json.dumps(color_checks),flush=True)

if __name__=='__main__':main()
