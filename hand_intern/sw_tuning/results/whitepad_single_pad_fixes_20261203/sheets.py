from propose import *
files=sorted(out.glob('[0-9][0-9][0-9]-[0-9][0-9][0-9]-[0-9][0-9][0-9][0-9].jpg'))
for i in range(0,len(files),8):
 imgs=[cv2.imread(str(p)) for p in files[i:i+8]]
 cv2.imwrite(str(out/f'check-{i:02}.jpg'),np.vstack(imgs),[cv2.IMWRITE_JPEG_QUALITY,75])
