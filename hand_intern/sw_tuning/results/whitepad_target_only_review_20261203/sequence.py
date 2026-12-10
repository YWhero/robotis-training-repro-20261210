from review import *
cases={(943,40):[0,280,295,300,306,308,309,310,312,320,330,350,370,390,420,500],(905,53):[0,100,120,140,155,165,168,169,170,171,175,180,190,200,220,260],(943,80):[0,340,360,376,380,390,394,395,396,397,400,405,410,430,450,480],(943,39):[0,280,300,330,360,390,410,430,450,459,460,470,479,480,481,487],(905,59):[0,130,160,190,214,240,260,280,299,300,310,318,319,320,321,322],(905,30):[0,190,215,230,237,238,240,245,250,255,265,275,285,300,310,340],(943,58):[0,290,330,350,370,390,400,410,420,421,430,439,440,441,442,445]}
for (t,ep),frames in cases.items():
 d=datasets[int(t==943)];m=d['masks'][ep];cap=cv2.VideoCapture(str(next((Path(d['input'])/'videos').glob(f'*/*/episode_{ep:06}.mp4')))); panels=[]
 with zipfile.ZipFile(m['input_mask']) as z:p=read(z,'arr_0.npy')
 for f in frames:
  cap.set(0 if False else cv2.CAP_PROP_POS_FRAMES,f);ok,img=cap.read();assert ok
  x=panel(img,p[f],str(t),f)[180:];cv2.putText(x,f'f{f}',(4,17),0,.55,(0,0,0),3);cv2.putText(x,f'f{f}',(4,17),0,.55,(255,255,255),1);panels.append(x)
 cv2.imwrite(f'sequence-{t}-{ep:03}.jpg',np.vstack([np.hstack(panels[i:i+4]) for i in range(0,16,4)]))
 cap.release()
