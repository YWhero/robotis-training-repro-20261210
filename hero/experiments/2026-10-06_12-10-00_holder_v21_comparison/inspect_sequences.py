"""Decode representative task sequences and the three historical exclusions."""
import json
from pathlib import Path
import cv2
from PIL import Image, ImageDraw
from audit_v21 import ROOT, DATA

if __name__=="__main__":
    rows=[]
    for key in ["726_729","730_732_733"]:
        audit=json.loads((ROOT/f"audit_{key}.json").read_text())
        groups={}
        for row in audit["episodes"]:groups.setdefault(row["source_task"],[]).append(row)
        for items in groups.values():rows.extend([items[0],items[len(items)//2]])
    audit=json.loads((ROOT/"audit_726_729.json").read_text())
    rows.extend(audit["episodes"][i] for i in [117,136,274])
    cv2.setNumThreads(1)
    results=[]
    for row in rows:
        cap=cv2.VideoCapture(str(DATA/f"original_{row['dataset']}"/row["video_path"]))
        release=row["low_gripper_frame"]
        marker=release if release is not None else int(row["frames"]*.75)
        indices=[int(row["frames"]*.2),int(row["frames"]*.5),marker,min(marker+15,row["frames"]-1),row["frames"]-1]
        image=Image.new("RGB",(1920,240),"white")
        for col,index in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok,frame=cap.read()
            if not ok:raise RuntimeError((row,index))
            panel=Image.fromarray(cv2.cvtColor(cv2.resize(frame,(384,216)),cv2.COLOR_BGR2RGB))
            image.paste(panel,(384*col,24))
            ImageDraw.Draw(image).text((384*col+4,4),f"{row['source_task'][5:11]} ep{row['episode']} source{row['source_episode']} frame{index}",fill="black")
        cap.release()
        path=ROOT/"frames"/f"sequence_{row['dataset']}_ep{row['episode']:03d}.jpg"
        image.save(path)
        results.append({"dataset":row["dataset"],"episode":row["episode"],"frames":indices,"image":str(path)})
    for key in ["726_729","730_732_733","excluded"]:
        selected=[row for row in results if (row["dataset"]==key and row["episode"] not in [117,136,274]) or
                  (key=="excluded" and row["dataset"]=="726_729" and row["episode"] in [117,136,274])]
        sheet=Image.new("RGB",(1920,240*len(selected)),"white")
        for i,row in enumerate(selected):sheet.paste(Image.open(row["image"]),(0,240*i))
        sheet.save(ROOT/("excluded_sequences.jpg" if key=="excluded" else f"sequences_{key}.jpg"))
    (ROOT/"sequence_inspection.json").write_text(json.dumps(results,indent=2)+"\n")
    print(f"Decoded {sum(len(row['frames']) for row in results)} temporal samples")
