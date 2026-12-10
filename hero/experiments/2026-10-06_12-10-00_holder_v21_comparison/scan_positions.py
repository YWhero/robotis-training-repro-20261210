"""Measure initial-frame image-space coverage with reviewed, task-specific heuristics.

These detections are analysis proxies, not calibrated poses or training labels.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from audit_v21 import ROOT

cv2.setNumThreads(1)
DEST=ROOT/"initial_frames"
DEST.mkdir(exist_ok=True)

def detect(image):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    white=cv2.inRange(hsv,(0,0,190),(180,55,255))
    white[:65]=0;white[195:]=0;white[:,:192]=0;white[:,448:]=0
    _,_,stats,centers=cv2.connectedComponentsWithStats(white)
    candidates=[]
    for (x,y,w,h,area),center in zip(stats[1:],centers[1:]):
        # Components clipped by our inspection ROI are not complete tip shapes.
        if x<=192 or x+w>=448 or y<=65 or y+h>=195:
            continue
        if 35<=area<=220 and 6<=w<=22 and 6<=h<=25 and w/h<=2:
            below=hsv[y+h:min(y+h+100,360),x-8:x+w+8]
            support=float(((below[:,:,1]<85)&(below[:,:,2]>90)).mean())
            if support>=0.60:
                candidates.append({"center":center.tolist(),"bbox":[int(x),int(y),int(w),int(h)],"support":support,"score":float(support*np.sqrt(area))})
    candidates.sort(key=lambda x:x["score"],reverse=True)
    dark=cv2.inRange(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),0,65)
    dark[:30]=0;dark[145:]=0;dark[:,:235]=0;dark[:,410:]=0
    _,_,stats,centers=cv2.connectedComponentsWithStats(dark)
    holes=[]
    for (x,y,w,h,area),center in zip(stats[1:],centers[1:]):
        if 35<=area<=500 and 9<=w<=35 and 5<=h<=23 and area/(w*h)>.5:
            holes.append({"center":center.tolist(),"bbox":[int(x),int(y),int(w),int(h)]})
    return candidates,holes

def scan(item):
    root,row=item
    cap=cv2.VideoCapture(str(root/row["video_path"]))
    ok,frame=cap.read();cap.release()
    result={"dataset":row["dataset"],"episode":row["episode"],"source_task":row["source_task"],"source_episode":row["source_episode"],"decoded":bool(ok)}
    if not ok:return result
    image=cv2.resize(frame,(640,360))
    candidates,holes=detect(image)
    result.update(tip_candidates=candidates,table_hole_candidates=holes)
    unique_tip=len(candidates)>0 and (len(candidates)==1 or candidates[0]["score"]>1.3*candidates[1]["score"])
    if unique_tip and len(holes)==1:
        result["tip_xy"]=candidates[0]["center"]
        result["hole_xy"]=holes[0]["center"]
        result["relative_tip_xy_hole_width"]=((np.array(result["tip_xy"])-result["hole_xy"])/holes[0]["bbox"][2]).tolist()
    for candidate in candidates[:1]:
        x,y,w,h=candidate["bbox"];cv2.rectangle(image,(x-4,y-4),(x+w+4,y+h+4),(0,0,255),2)
    for candidate in holes:
        x,y,w,h=candidate["bbox"];cv2.rectangle(image,(x-3,y-3),(x+w+3,y+h+3),(255,0,0),1)
    path=DEST/f"{row['dataset']}_ep{row['episode']:03d}.jpg"
    cv2.imwrite(str(path),image)
    result["image"]=str(path)
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--reuse-scan",action="store_true")
    args=parser.parse_args()
    items=[]
    for key in ["726_729","730_732_733"]:
        audit=json.loads((ROOT/f"audit_{key}.json").read_text())
        items.extend((Path(audit["root"]),row) for row in audit["episodes"])
    if args.reuse_scan:
        results=json.loads((ROOT/"position_scan.json").read_text())["episodes"]
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(scan,items))
    review_path=ROOT/"manual_review.json"
    if review_path.exists():
        rejected={(row["dataset"],row["episode"]):row["reason"] for row in json.loads(review_path.read_text())["rejected_tip_detections"]}
        for row in results:
            if (row["dataset"],row["episode"]) in rejected:
                row["manual_rejection"]=rejected[(row["dataset"],row["episode"])]
                for key in ["tip_xy","hole_xy","relative_tip_xy_hole_width"]:row.pop(key,None)
    report={"coordinate_frame":"640x360 resized left-head first frame",
            "limitation":"Heuristic detections reviewed on representative/extreme frames; no camera calibration, 3D pose or centimeter coverage claim.","episodes":results,"tasks":{}}
    review=[]
    for task in sorted({row["source_task"] for row in results}):
        rows=[row for row in results if row["source_task"]==task]
        good=[row for row in rows if "tip_xy" in row]
        xy=np.array([row["tip_xy"] for row in good]);relative=np.array([row["relative_tip_xy_hole_width"] for row in good])
        report["tasks"][task]={"episodes":len(rows),"decoded":sum(row["decoded"] for row in rows),"unambiguous_detections":len(good),
                               "tip_mean_px":xy.mean(axis=0).tolist() if len(good) else None,"tip_std_px":xy.std(axis=0).tolist() if len(good) else None,
                               "tip_range_px":np.ptp(xy,axis=0).tolist() if len(good) else None,
                               "table_relative_std_hole_width":relative.std(axis=0).tolist() if len(good) else None}
        if good:
            for axis in [0,1]:
                review.extend([good[int(xy[:,axis].argmin())],good[int(xy[:,axis].argmax())]])
    review=list({row["image"]:row for row in review}.values())
    sheet=Image.new("RGB",(1600,205*((len(review)+3)//4)),"white")
    for i,row in enumerate(review):
        img=Image.open(row["image"]);img.thumbnail((400,180));x,y=(i%4)*400,(i//4)*205
        sheet.paste(img,(x,y+23));ImageDraw.Draw(sheet).text((x+3,y+3),f"{row['source_task'][5:11]} ep{row['episode']} tip {np.round(row['tip_xy'],1)}",fill="black")
    sheet.save(ROOT/"position_extremes.jpg")
    (ROOT/"position_scan.json").write_text(json.dumps(report,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for task in report["tasks"]:
        rows=[row for row in results if row["source_task"]==task and "tip_xy" in row]
        if not rows:continue
        xy=np.array([row["tip_xy"] for row in rows]);relative=np.array([row["relative_tip_xy_hole_width"] for row in rows])
        axes[0].scatter(xy[:,0],xy[:,1],s=10,alpha=.5,label=task[5:11])
        axes[1].scatter(relative[:,0],relative[:,1],s=10,alpha=.5,label=task[5:11])
    for ax in axes:ax.invert_yaxis();ax.grid(alpha=.2);ax.legend(title="Source task")
    axes[0].set(xlabel="Tip x (pixels)",ylabel="Tip y (pixels)",title="Initial left-head image: holder-tip proxy")
    axes[1].set(xlabel="(tip x - table-hole x) / hole width",ylabel="(tip y - table-hole y) / hole width",title="Table landmark relative proxy; not 3D")
    fig.tight_layout();fig.savefig(ROOT/"holder_position_coverage.png",dpi=180);fig.savefig(ROOT/"holder_position_coverage.svg");plt.close(fig)
    print(json.dumps(report["tasks"],indent=2),flush=True)
