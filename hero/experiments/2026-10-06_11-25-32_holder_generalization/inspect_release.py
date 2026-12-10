"""Extract sparse frames near low gripper commands; visually verify semantics."""
import concurrent.futures
import json
import numpy as np
from PIL import Image, ImageDraw
from inspect_sample import ROOT, action, episode_ids, episodes, extract

if __name__ == "__main__":
    audit = json.loads((ROOT/"data_inspection.json").read_text())
    selected = {}
    for item in audit["video_samples"]:
        selected.setdefault(item["task"], item)
    requests = []
    for task, item in selected.items():
        index = item["episode"]
        commands = action[episode_ids == index,15]
        candidates = np.flatnonzero(commands < 0.1)
        if len(candidates) == 0:
            continue
        ep = episodes[index]
        key = "videos/observation.images.rgb.cam_left_head"
        path = f"videos/observation.images.rgb.cam_left_head/chunk-{ep[key+'/chunk_index']:03d}/file-{ep[key+'/file_index']:03d}.mp4"
        for offset in [0,15]:
            frame = min(int(candidates[0])+offset, len(commands)-1)
            requests.append({"task":task,"episode":index,"source_episode":item["source_episode"],
                             "camera":"cam_left_head","fraction":f"low_gripper_frame{frame}",
                             "timestamp":ep[key+"/from_timestamp"]+frame/15,
                             "video_path":path,"output":str(ROOT/"frames"/f"ep{index:03d}_gripperlow_{offset}.jpg"),
                             "gripper_action":float(commands[frame])})
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(extract, requests))
    sheet = Image.new("RGB", (1280,395*((len(results)+1)//2)), "white")
    for i,item in enumerate(results):
        if item["ok"]:
            img=Image.open(item["output"]);img.thumbnail((640,360))
            x,y=(i%2)*640,(i//2)*395
            sheet.paste(img,(x,y+25))
            ImageDraw.Draw(sheet).text((x+5,y+4),f"{item['task'][5:11]} ep{item['episode']} {item['fraction']}",fill="black")
    sheet.save(ROOT/"contact_release.jpg")
    (ROOT/"release_inspection.json").write_text(json.dumps(results,indent=2)+"\n")
